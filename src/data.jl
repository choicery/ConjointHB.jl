"""
    CBCData(df; attributes, id = :resp_id, task = :task, choice = :choice,
            none = nothing, levels = Dict(), linear = String[])

Choice data in long format: one row per alternative shown in a choice task.

- `attributes`: the attribute columns. An attribute is categorical and effects
  coded unless it is listed in `linear`; the last level is the reference level.
- `id`, `task`, `choice`: respondent, task and choice columns. In every task
  use binary indicators. Exactly one row must have `choice == 1`.
- `none`: optional column marking the "None" alternative (`1`/`true`). Attribute
  values on these rows are ignored and may be empty.
- `levels`: optional `Dict(attribute => [level, ...])` that fixes the level order
  of an attribute. Without it, numeric levels are sorted and text levels keep the
  order in which they first appear in the data. The order determines the reference
  level and can affect finite Monte Carlo estimates.
- `linear`: optional attributes with a linear effect. Each one gets a single
  coefficient instead of one per level. `linear = ["Price"]` uses the numbers of a
  numeric column. In a text column it reads the number from level names such as
  `"EUR 59"` or `"3.5 liters"`. Names without one clear number, such as
  `"1,500 W"`, raise an error. Set the values by level name in that case:
  `linear = Dict("Power" => Dict("1,500 W" => 1500, "1,800 W" => 1800))`.
  In this form, `"Price" => nothing` reads the numbers from the level names.

Rows are grouped by respondent and task; within a task the row order is kept.
"""
struct CBCData
    attributes::Vector{String}
    levels::Vector{Vector{String}}
    values::Vector{Vector{Float64}}  # level values of a linear attribute, empty if categorical
    has_none::Bool
    ids::Vector{Any}
    X::Array{Float64, 3}         # parameters x alternatives x tasks
    n_alts::Vector{Int}
    choice::Vector{Int}          # position of the chosen alternative within its task
    resp_start::Vector{Int}
    resp_stop::Vector{Int}
end

n_respondents(d::CBCData) = length(d.ids)
n_tasks(d::CBCData) = length(d.choice)
n_params(d::CBCData) = sum(_n_coefficients.(d.levels, d.values)) + d.has_none

# One coefficient for a linear attribute, K - 1 for a categorical one.
_n_coefficients(levels, values) = isempty(values) ? length(levels) - 1 : 1

# Design value of x for a linear attribute: centered at the unweighted mean of the level
# values and divided by half their range.
_linear_code(values, x) = (x - mean(values)) / ((maximum(values) - minimum(values)) / 2)

function Base.show(io::IO, d::CBCData)
    linear = d.attributes[.!isempty.(d.values)]
    print(io, "CBCData: $(n_respondents(d)) respondents, $(n_tasks(d)) tasks, ",
          "$(length(d.attributes)) attributes, ", isempty(linear) ? "" : "linear: $(join(linear, ", ")), ",
          "none option: $(d.has_none ? "yes" : "no")")
end

function _binary_column(df, name)
    flags = falses(nrow(df))
    for (i, v) in enumerate(df[!, string(name)])
        x = v isa AbstractString ? lowercase(strip(v)) : v
        if x isa Real && (x == 0 || x == 1)
            flags[i] = x == 1
        elseif x isa AbstractString && x in ("0", "1", "true", "false")
            flags[i] = x in ("1", "true")
        else
            throw(ArgumentError("column $name, row $i: expected 0/1 or false/true"))
        end
    end
    return flags
end

function _level_order(values, given)
    given !== nothing && return String.(string.(given))
    present = [v for v in values if !ismissing(v) && !(v isa AbstractString && isempty(strip(v)))]
    if all(v -> v isa Number, present)
        return string.(sort(unique(present)))
    end
    return unique(string.(present))
end

# The number in a level name such as "EUR 59" or "3.5 liters", and the text around it.
# Returns nothing unless the name has exactly one clear number: commas and more than two
# decimal places are refused because "1,500" and "1.500" can mean 1500 or 1.5.
function _number_in_text(text)
    m = match(r"^([^0-9]*)([0-9]+(?:\.[0-9]{1,2})?)([^0-9]*)$", text)
    m === nothing && return nothing
    before, number, after = String.(m.captures)
    (occursin(r"[.,]$", before) || occursin(r"[¼-¾⅐-⅞]", text)) && return nothing
    negative = occursin(r"(^|\s)[-−]$", before)
    negative && (before = chop(before))
    occursin(r"[-−\x{2013}\x{2014}]", replace(before, r"(?<=\p{L})-(?=\p{L})" => "")) && return nothing
    # Spaces, case and a plural s do not make a different unit.
    unit = replace(lowercase(before * " " * after), r"s\b" => "", r"\s" => "")
    return (value = (negative ? -1 : 1) * parse(Float64, number), unit = unit)
end

# Numeric values of a linear attribute in level order. `numbers` holds the levels that are
# numbers in the data, `given` the user's Dict(level => value) or nothing.
function _linear_values(attr, levels, numbers, given)
    values, units = Float64[], String[]
    if given === nothing
        for l in levels
            if haskey(numbers, l)
                push!(values, numbers[l])
                continue
            end
            found = _number_in_text(l)
            found === nothing && throw(ArgumentError("linear attribute \"$attr\": level \"$l\" has no clear number. " *
                "Set the values by level name, for example linear = Dict(\"$attr\" => Dict(\"$l\" => value, ...))"))
            push!(values, found.value); push!(units, found.unit)
        end
        allequal(units) || throw(ArgumentError("linear attribute \"$attr\": the level names differ in more than the number " *
            "($(join(levels, ", "))). Set the values by level name with linear = Dict(\"$attr\" => Dict(level => value, ...))"))
    else
        given isa AbstractDict || throw(ArgumentError("linear attribute \"$attr\": give the values as Dict(level => value, ...)"))
        by_name = Dict(string(k) => v for (k, v) in given)
        for l in keys(by_name)
            l in levels || throw(ArgumentError("linear attribute \"$attr\": unknown level \"$l\""))
        end
        for l in levels
            v = get(by_name, l, missing)
            v isa Real || throw(ArgumentError("linear attribute \"$attr\": no numeric value for level \"$l\""))
            push!(values, v)
        end
    end
    all(isfinite, values) || throw(ArgumentError("linear attribute \"$attr\": all values must be finite"))
    maximum(values) > minimum(values) || throw(ArgumentError("linear attribute \"$attr\": all values are equal"))
    return values
end

function CBCData(df::AbstractDataFrame; attributes, id = :resp_id, task = :task,
                 choice = :choice, none = nothing, levels = Dict(), linear = String[])
    attrs = String.(string.(collect(attributes)))
    isempty(df) && throw(ArgumentError("expected at least one choice task"))
    allunique(attrs) || throw(ArgumentError("attribute names must be unique"))
    "resp_id" in attrs && throw(ArgumentError("resp_id is reserved for respondent IDs"))
    isempty(attrs) && throw(ArgumentError("give at least one attribute"))
    for col in vcat([string(id), string(task), string(choice)], attrs, none === nothing ? String[] : [string(none)])
        col in names(df) || throw(ArgumentError("column \"$col\" not found"))
    end
    given = Dict(string(k) => v for (k, v) in levels)

    all(a -> a in attrs, keys(given)) || throw(ArgumentError("levels contains an unknown attribute"))
    linear isa Union{AbstractString, Symbol} && (linear = [linear])
    linear_spec = linear isa AbstractDict ? Dict{String, Any}(string(k) => v for (k, v) in linear) :
                  Dict{String, Any}(string(a) => nothing for a in linear)
    for a in keys(linear_spec)
        a in attrs || throw(ArgumentError("linear contains an unknown attribute \"$a\""))
    end
    idcol, taskcol = df[!, string(id)], df[!, string(task)]
    chosen_flags = _binary_column(df, choice)
    any(ismissing, idcol) && throw(ArgumentError("respondent ids must not be missing"))
    any(ismissing, taskcol) && throw(ArgumentError("task numbers must not be missing"))
    is_none = none === nothing ? falses(nrow(df)) : _binary_column(df, none)
    has_none = any(is_none)

    level_lists = Vector{Vector{String}}()
    value_lists = Vector{Vector{Float64}}()
    lookup = Vector{Dict{String, Int}}()
    for a in attrs
        lv = _level_order(df[.!is_none, a], get(given, a, nothing))
        length(lv) >= 2 || throw(ArgumentError("attribute \"$a\" needs at least two levels"))
        allunique(lv) || throw(ArgumentError("attribute $a has duplicate levels"))
        any(l -> isempty(strip(l)), lv) && throw(ArgumentError("attribute $a has an empty level"))
        push!(level_lists, lv)
        if haskey(linear_spec, a)
            numbers = Dict(string(v) => Float64(v) for v in Iterators.flatten((df[.!is_none, a], get(given, a, ()))) if v isa Real)
            push!(value_lists, _linear_values(a, lv, numbers, linear_spec[a]))
        else
            push!(value_lists, Float64[])
        end
        push!(lookup, Dict(l => i for (i, l) in enumerate(lv)))
    end

    # Stable sort by respondent, then task; keeps the alternative order in each task.
    perm = sortperm(collect(zip(idcol, taskcol)); alg = Base.Sort.MergeSort)
    groups = Vector{UnitRange{Int}}()
    start = 1
    for k in 2:(length(perm) + 1)
        if k > length(perm) || (idcol[perm[k]], taskcol[perm[k]]) != (idcol[perm[start]], taskcol[perm[start]])
            push!(groups, start:(k - 1))
            start = k
        end
    end

    p = sum(_n_coefficients.(level_lists, value_lists)) + has_none
    max_alts = maximum(length, groups)
    X = zeros(p, max_alts, length(groups))
    n_alts = zeros(Int, length(groups))
    chosen = zeros(Int, length(groups))
    ids = Any[]
    resp_start, resp_stop = Int[], Int[]

    for (t, g) in enumerate(groups)
        rows = perm[g]
        rid = idcol[rows[1]]
        if isempty(ids) || ids[end] != rid
            push!(ids, rid); push!(resp_start, t); push!(resp_stop, t)
        else
            resp_stop[end] = t
        end
        length(rows) >= 2 || throw(ArgumentError("respondent $rid, task $(taskcol[rows[1]]) has fewer than two alternatives"))
        n_alts[t] = length(rows)
        count(is_none[rows]) <= 1 || throw(ArgumentError(
            "respondent $rid, task $(taskcol[rows[1]]): multiple None alternatives"))
        picks = findall(chosen_flags[rows])
        length(picks) == 1 || throw(ArgumentError(
            "respondent $rid, task $(taskcol[rows[1]]): expected exactly one chosen alternative, found $(length(picks))"))
        chosen[t] = picks[1]
        for (j, r) in enumerate(rows)
            if is_none[r]
                X[p, j, t] = 1.0
                continue
            end
            col = 1
            for (a_idx, a) in enumerate(attrs)
                k = length(level_lists[a_idx])
                v = df[r, a]
                key = ismissing(v) ? "" : string(v)
                isempty(strip(key)) && throw(ArgumentError("respondent $rid: missing value for attribute \"$a\""))
                level = get(lookup[a_idx], key, 0)
                level == 0 && throw(ArgumentError("respondent $rid: unknown level \"$key\" for attribute \"$a\""))
                if !isempty(value_lists[a_idx])
                    X[col, j, t] = _linear_code(value_lists[a_idx], value_lists[a_idx][level])
                elseif level == k
                    X[col:(col + k - 2), j, t] .= -1.0
                else
                    X[col + level - 1, j, t] = 1.0
                end
                col += _n_coefficients(level_lists[a_idx], value_lists[a_idx])
            end
        end
    end
    return CBCData(attrs, level_lists, value_lists, has_none, ids, X, n_alts, chosen, resp_start, resp_stop)
end

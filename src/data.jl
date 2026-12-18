"""
    CBCData(df; attributes, id = :resp_id, task = :task, choice = :choice,
            none = nothing, levels = Dict())

Choice data in long format: one row per alternative shown in a choice task.

- `attributes`: the attribute columns. Every attribute is treated as categorical
  and effects coded; the last level is the reference level.
- `id`, `task`, `choice`: respondent, task and choice columns. In every task
  use binary indicators. Exactly one row must have `choice == 1`.
- `none`: optional column marking the "None" alternative (`1`/`true`). Attribute
  values on these rows are ignored and may be empty.
- `levels`: optional `Dict(attribute => [level, ...])` that fixes the level order
  of an attribute. Without it, numeric levels are sorted and text levels keep the
  order in which they first appear in the data. The order determines the reference
  level and can affect finite Monte Carlo estimates.

Rows are grouped by respondent and task; within a task the row order is kept.
"""
struct CBCData
    attributes::Vector{String}
    levels::Vector{Vector{String}}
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
n_params(d::CBCData) = sum(length(l) - 1 for l in d.levels) + d.has_none

function Base.show(io::IO, d::CBCData)
    print(io, "CBCData: $(n_respondents(d)) respondents, $(n_tasks(d)) tasks, ",
          "$(length(d.attributes)) attributes, none option: $(d.has_none ? "yes" : "no")")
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

function CBCData(df::AbstractDataFrame; attributes, id = :resp_id, task = :task,
                 choice = :choice, none = nothing, levels = Dict())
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
    idcol, taskcol = df[!, string(id)], df[!, string(task)]
    chosen_flags = _binary_column(df, choice)
    any(ismissing, idcol) && throw(ArgumentError("respondent ids must not be missing"))
    any(ismissing, taskcol) && throw(ArgumentError("task numbers must not be missing"))
    is_none = none === nothing ? falses(nrow(df)) : _binary_column(df, none)
    has_none = any(is_none)

    level_lists = Vector{Vector{String}}()
    lookup = Vector{Dict{String, Int}}()
    for a in attrs
        lv = _level_order(df[.!is_none, a], get(given, a, nothing))
        length(lv) >= 2 || throw(ArgumentError("attribute \"$a\" needs at least two levels"))
        allunique(lv) || throw(ArgumentError("attribute $a has duplicate levels"))
        any(l -> isempty(strip(l)), lv) && throw(ArgumentError("attribute $a has an empty level"))
        push!(level_lists, lv)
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

    p = sum(length(l) - 1 for l in level_lists) + has_none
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
                level = get(lookup[a_idx], key, 0)
                level == 0 && throw(ArgumentError("respondent $rid: unknown level \"$key\" for attribute \"$a\""))
                if level == k
                    X[col:(col + k - 2), j, t] .= -1.0
                else
                    X[col + level - 1, j, t] = 1.0
                end
                col += k - 1
            end
        end
    end
    return CBCData(attrs, level_lists, has_none, ids, X, n_alts, chosen, resp_start, resp_stop)
end

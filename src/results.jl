# Effects-coded parameters -> one utility per level (reference level = minus the sum
# of the others), followed by the None utility when the data have a None option.
function _expand(data::CBCData, b::AbstractVector{Float64})
    out = Float64[]
    col = 1
    for lv in data.levels
        k = length(lv)
        coded = b[col:(col + k - 2)]
        append!(out, coded)
        push!(out, -sum(coded))
        col += k - 1
    end
    data.has_none && push!(out, b[end])
    return out
end

_level_labels(data::CBCData) =
    vcat([a * ": " * l for (a, lv) in zip(data.attributes, data.levels) for l in lv],
         data.has_none ? ["None"] : String[])

function _attribute_ranges(data::CBCData, u::AbstractVector{Float64})
    ranges = Float64[]
    col = 1
    for lv in data.levels
        k = length(lv)
        push!(ranges, maximum(u[col:(col + k - 1)]) - minimum(u[col:(col + k - 1)]))
        col += k
    end
    return ranges
end

# Zero-centered diffs: scale a respondent's utilities so that the attribute ranges
# average 100 points. Makes respondents comparable; the None utility is scaled too.
function _zc_diffs(data::CBCData, u::AbstractVector{Float64})
    avg = mean(_attribute_ranges(data, u))
    return avg > 1e-10 ? u .* (100.0 / avg) : copy(u)
end

_raw_matrix(fit::HBFit) = reduce(vcat, (_expand(fit.data, fit.beta[h, :])' for h in 1:size(fit.beta, 1)))

"""
    partworths(fit::HBFit; scale = :zc)

Individual part-worth utilities, one row per respondent, one column per level
(`"Attribute: Level"`), plus `"None"` when the data have a None option.

- `scale = :zc` (default): zero-centered diffs, the attribute ranges of every
  respondent average 100 points.
- `scale = :raw`: utilities on the logit scale, as used for choice predictions.
"""
function partworths(fit::HBFit; scale::Symbol = :zc)
    scale in (:zc, :raw) || throw(ArgumentError("scale must be :zc or :raw"))
    raw = _raw_matrix(fit)
    U = scale === :raw ? raw : reduce(vcat, (_zc_diffs(fit.data, raw[h, :])' for h in 1:size(raw, 1)))
    df = DataFrame(U, _level_labels(fit.data))
    insertcols!(df, 1, :resp_id => fit.data.ids, :rlh => fit.rlh)
    return df
end

"""
    importances(fit::HBFit)

Attribute importances in percent per respondent: the range of an attribute's
utilities divided by the sum of all ranges. None is excluded. Rows add up to 100.
If all ranges are zero, importances are undefined and returned as missing.
"""
function importances(fit::HBFit)
    raw = _raw_matrix(fit)
    imp = Matrix{Union{Missing, Float64}}(missing, size(raw, 1), length(fit.data.attributes))
    for h in 1:size(raw, 1)
        r = _attribute_ranges(fit.data, raw[h, :])
        sum(r) > 0 && (imp[h, :] .= 100 .* r ./ sum(r))
    end
    df = DataFrame(imp, fit.data.attributes)
    insertcols!(df, 1, :resp_id => fit.data.ids)
    return df
end

"""
    summarize(fit::HBFit)

Sample summary: mean and standard deviation (across respondents) of the
zero-centered part-worths per level, and the mean importance of each attribute.
"""
function summarize(fit::HBFit)
    pw = partworths(fit)
    imp = importances(fit)
    attr, level, util, sd, importance = String[], String[], Float64[], Float64[], Union{Missing, Float64}[]
    for (a, lv) in zip(fit.data.attributes, fit.data.levels), l in lv
        col = pw[!, a * ": " * l]
        push!(attr, a); push!(level, l); push!(util, mean(col)); push!(sd, std(col))
        values = skipmissing(imp[!, a])
        push!(importance, isempty(values) ? missing : mean(values))
    end
    if fit.data.has_none
        push!(attr, "None"); push!(level, "None"); push!(util, mean(pw[!, "None"]))
        push!(sd, std(pw[!, "None"])); push!(importance, missing)
    end
    return DataFrame(attribute = attr, level = level, utility = util, sd = sd, importance = importance)
end

"""
    shares(fit::HBFit, products; none = true)

Shares of preference (logit rule) for a market scenario, averaged over respondents.
`products` is a vector of products, each a `Dict` or named tuple mapping every
attribute to one of its levels. With `none = true` (and a None option in the data)
the None alternative competes as well. Returns shares in percent.

```julia
shares(fit, [Dict("Color" => "Black", "Window" => "Yes", "Capacity" => "5.0 liters",
                  "Power" => "1,800 W", "Price" => "EUR 89"),
             Dict("Color" => "Cream", "Window" => "No", "Capacity" => "3.5 liters",
                  "Power" => "1,500 W", "Price" => "EUR 59")])
```
"""
function shares(fit::HBFit, products; none::Bool = true)
    d = fit.data
    isempty(products) && throw(ArgumentError("give at least one product"))
    raw = _raw_matrix(fit)
    rows = Vector{Vector{Int}}()
    for (i, prod) in enumerate(products)
        spec = Dict(string(k) => string(v) for (k, v) in pairs(prod))
        idx = Int[]
        col = 0
        for (a, lv) in zip(d.attributes, d.levels)
            haskey(spec, a) || throw(ArgumentError("product $i: attribute \"$a\" missing"))
            pos = findfirst(==(spec[a]), lv)
            pos === nothing && throw(ArgumentError("product $i: unknown level \"$(spec[a])\" for \"$a\""))
            push!(idx, col + pos)
            col += length(lv)
        end
        push!(rows, idx)
    end
    with_none = none && d.has_none
    n_alt = length(rows) + with_none
    total = zeros(n_alt)
    v = zeros(n_alt)
    for h in 1:size(raw, 1)
        for (j, idx) in enumerate(rows)
            v[j] = sum(raw[h, idx])
        end
        with_none && (v[end] = raw[h, end])
        e = exp.(v .- maximum(v))
        total .+= e ./ sum(e)
    end
    labels = vcat(["Product $j" for j in 1:length(rows)], with_none ? ["None"] : String[])
    return DataFrame(alternative = labels, share = 100 .* total ./ size(raw, 1))
end

"""
    export_individual(fit::HBFit, directory; overwrite = false)

Write three CSV files with one row per respondent and a shared resp_id column.
Both part-worth tables include RLH and, when modeled, the None utility.
Importances are percentages for product attributes only. Returns the file paths.
Existing files are protected unless overwrite is explicitly enabled.
"""
function export_individual(fit::HBFit, directory::AbstractString; overwrite::Bool = false)
    paths = (raw = joinpath(directory, "partworths_raw.csv"),
             zc = joinpath(directory, "partworths_zc.csv"),
             importance = joinpath(directory, "importances.csv"))
    mkpath(directory)
    if !overwrite && any(ispath, paths)
        throw(ArgumentError("individual results already exist in $directory. Choose another directory or set overwrite = true"))
    end
    CSV.write(paths.raw, partworths(fit; scale = :raw))
    CSV.write(paths.zc, partworths(fit))
    CSV.write(paths.importance, importances(fit))
    return paths
end

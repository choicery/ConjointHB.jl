# Convergence diagnostics after Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021):
# rank-normalized split R-hat (maximum of bulk and folded) and bulk effective sample size.

function _rank_normalize(x::AbstractVector{Float64})
    n = length(x)
    perm = sortperm(x)
    ranks = zeros(n)
    i = 1
    while i <= n
        j = i
        while j < n && x[perm[j + 1]] == x[perm[i]]
            j += 1
        end
        for k in i:j
            ranks[perm[k]] = (i + j) / 2
        end
        i = j + 1
    end
    return [quantile(Normal(), (r - 3 / 8) / (n + 1 / 4)) for r in ranks]
end

function _split(x::AbstractVector{Float64}, n_chains::Int, n_draws::Int)
    half = div(n_draws, 2)
    parts = Vector{Vector{Float64}}()
    for c in 1:n_chains
        off = (c - 1) * n_draws
        push!(parts, x[(off + 1):(off + half)])
        push!(parts, x[(off + n_draws - half + 1):(off + n_draws)])
    end
    return parts, half
end

function _var_plus(parts, half)
    W = mean(var.(parts))
    B = half * var(mean.(parts))
    return W, ((half - 1) * W + B) / half
end

function _split_rhat(x, n_chains, n_draws)
    parts, half = _split(x, n_chains, n_draws)
    W, vp = _var_plus(parts, half)
    W <= 1e-12 && return NaN
    return sqrt(max(vp / W, 0.0))
end

"""
    rhat(chains::Vector{<:AbstractVector})

Rank-normalized split R-hat, the larger of the bulk and the folded value.
"""
function rhat(chains::Vector{<:AbstractVector})
    n_chains, n_draws = length(chains), length(chains[1])
    (n_chains < 2 || n_draws < 4) && return NaN
    x = reduce(vcat, Vector{Float64}.(chains))
    maximum(x) - minimum(x) < 1e-12 && return NaN
    bulk = _split_rhat(_rank_normalize(x), n_chains, n_draws)
    folded = abs.(x .- median(x))
    maximum(folded) - minimum(folded) < 1e-12 && return bulk
    return max(bulk, _split_rhat(_rank_normalize(folded), n_chains, n_draws))
end

"""
    ess(chains::Vector{<:AbstractVector})

Rank-normalized bulk effective sample size (split chains, Geyer's initial positive sequence).
"""
function ess(chains::Vector{<:AbstractVector})
    n_chains, n_draws = length(chains), length(chains[1])
    n_draws < 4 && return NaN
    x = reduce(vcat, Vector{Float64}.(chains))
    maximum(x) - minimum(x) < 1e-12 && return NaN
    parts, half = _split(_rank_normalize(x), n_chains, n_draws)
    W, vp = _var_plus(parts, half)
    (W <= 1e-12 || vp <= 1e-12) && return NaN
    m = length(parts) * half
    rho = ones(half)
    tau = -1.0
    for lag in 1:(half - 1)
        vg = sum(sum((pc[i + lag] - pc[i])^2 for i in 1:(half - lag)) for pc in parts)
        rho[lag + 1] = 1.0 - vg / (length(parts) * (half - lag)) / (2.0 * vp)
        if isodd(lag)
            pair = rho[lag] + rho[lag + 1]
            pair < 0 && break
            tau += 2.0 * pair
        end
    end
    return min(Float64(m), max(1.0, m / max(tau, 1.0)))
end

"""
    diagnostics(fit::HBFit)

Convergence and fit summary as a named tuple:

- `rhat_max`: largest R-hat over the population means and all elements of the covariance matrix
- `rhat_mu_max`, `rhat_sigma_max`: the same split by block
- `ess_mu_min`: smallest bulk effective sample size of the population means
- `ess_sigma_min`: smallest bulk effective sample size of the covariance elements
- `acceptance`: mean Metropolis acceptance rate including burn-in
- `rlh_mean`: mean root likelihood over respondents (every tenth posterior draw, starting at draw 1), `rlh_chance` the value of random choice

For final inference, aim for four or more chains and R-hat below 1.01.
Check effective sample sizes and rerun longer if necessary. R-hat requires
two or more chains here. An undefined diagnostic propagates as NaN to its
summary so that constant chains cannot be silently ignored.
"""
function diagnostics(fit::HBFit)
    cols(draws, k) = [d[:, k] for d in draws]
    rmu = [rhat(cols(fit.mu_draws, k)) for k in 1:size(fit.mu_draws[1], 2)]
    rsig = [rhat(cols(fit.sigma_draws, k)) for k in 1:size(fit.sigma_draws[1], 2)]
    emu = [ess(cols(fit.mu_draws, k)) for k in 1:size(fit.mu_draws[1], 2)]
    esig = [ess(cols(fit.sigma_draws, k)) for k in 1:size(fit.sigma_draws[1], 2)]
    d = fit.data
    chance = mean(exp(mean(-log(d.n_alts[t]) for t in d.resp_start[h]:d.resp_stop[h])) for h in 1:n_respondents(d))
    return (rhat_max = maximum(vcat(rmu, rsig)), rhat_mu_max = maximum(rmu),
            rhat_sigma_max = maximum(rsig), ess_mu_min = minimum(emu), ess_sigma_min = minimum(esig),
            acceptance = mean(fit.acceptance), rlh_mean = mean(fit.rlh), rlh_chance = chance)
end

"""
    HBFit

Result of [`hb`](@ref). Use [`partworths`](@ref), [`importances`](@ref),
[`summarize`](@ref), [`diagnostics`](@ref) and [`shares`](@ref) to read it.
"""
struct HBFit
    data::CBCData
    settings::NamedTuple
    beta::Matrix{Float64}                 # respondents x parameters, posterior means of the coded coefficients
    rlh::Vector{Float64}                  # root likelihood per respondent
    mu_draws::Vector{Matrix{Float64}}     # per chain: stored draws x parameters
    sigma_draws::Vector{Matrix{Float64}}  # per chain: stored draws x lower triangle of Sigma
    acceptance::Vector{Float64}           # mean acceptance rate per chain
end

function Base.show(io::IO, fit::HBFit)
    d = diagnostics(fit)
    s = fit.settings
    print(io, "HBFit: $(n_respondents(fit.data)) respondents, $(s.chains) chains x ",
          "($(s.burnin) burn-in + $(s.draws) draws)\n",
          "  mean RLH $(round(d.rlh_mean, digits = 3)) (chance $(round(d.rlh_chance, digits = 3))), ",
          "max R-hat $(round(d.rhat_max, digits = 3)), acceptance $(round(100 * d.acceptance, digits = 1)) %")
end

"""
    hb(data::CBCData; burnin = 10_000, draws = 10_000, chains = 2, thin = 5, seed = 42,
       prior_variance = 4.0, df_offset = 5, mean_prior_variance = 100.0,
       target_accept = 0.3, progress = true)

Estimate a hierarchical Bayes multinomial logit model.

Lower level: each respondent's utilities `beta_h` are drawn with a random-walk
Metropolis step whose covariance follows the current population covariance; the
step size is tuned during burn-in toward `target_accept`.

Upper level: `beta_h ~ N(mu, Sigma)`. `mu` has the prior `N(0, mean_prior_variance * Sigma)`,
`Sigma` an inverse Wishart prior with `n_params + df_offset` degrees of freedom whose
scale is `(df_offset - 1)` times the effects-coded prior covariance with diagonal
`prior_variance * (K - 1) / K` for a K-level categorical attribute and `prior_variance`
for a linear coefficient and for None.

Point estimates are the posterior means over all post-burn-in iterations of all chains.
`thin` only controls how many upper-level draws are kept for convergence diagnostics.
Chains run in parallel when Julia is started with several threads; results do not
depend on the number of threads.
"""
function hb(data::CBCData; burnin::Integer = 10_000, draws::Integer = 10_000, chains::Integer = 2,
            thin::Integer = 5, seed::Integer = 42, prior_variance::Real = 4.0, df_offset::Integer = 5,
            mean_prior_variance::Real = 100.0, target_accept::Real = 0.3, progress::Bool = true)
    burnin >= 0 || throw(ArgumentError("burnin must be >= 0"))
    draws >= 4 * thin || throw(ArgumentError("draws must be at least 4 * thin"))
    chains >= 1 || throw(ArgumentError("chains must be >= 1"))
    thin >= 1 || throw(ArgumentError("thin must be >= 1"))
    isfinite(Float64(prior_variance)) && Float64(prior_variance) > 0 || throw(ArgumentError("prior_variance must be finite and > 0"))
    df_offset >= 2 || throw(ArgumentError("df_offset must be >= 2"))
    isfinite(Float64(mean_prior_variance)) && Float64(mean_prior_variance) > 0 || throw(ArgumentError("mean_prior_variance must be finite and > 0"))
    0 < target_accept < 1 || throw(ArgumentError("target_accept must be between 0 and 1"))

    settings = (burnin = Int(burnin), draws = Int(draws), chains = Int(chains), thin = Int(thin),
                seed = Int(seed), prior_variance = Float64(prior_variance), df_offset = Int(df_offset),
                mean_prior_variance = Float64(mean_prior_variance), target_accept = Float64(target_accept))
    progress && println("ConjointHB: $(n_respondents(data)) respondents, $(n_params(data)) parameters, $(chains) chains")
    tasks = [Threads.@spawn _run_chain(data, settings, c, progress) for c in 1:chains]
    results = fetch.(tasks)

    total = sum(r.n_kept for r in results)
    beta = sum(r.beta_sum for r in results) ./ total
    rlh = sum(r.rlh_sum for r in results) ./ max.(sum(r.rlh_count for r in results), 1)
    return HBFit(data, settings, beta, rlh, [r.mu_draws for r in results],
                 [r.sigma_draws for r in results], [r.acceptance for r in results])
end

# Prior covariance for effects-coded parameters: for an attribute with K levels the
# K-1 coded parameters get (K-1)/K * v on the diagonal and -1/K * v off it, so every
# level (including the reference level) has the same prior variance. A linear
# coefficient and None get variance v and no covariance with other coefficients.
function effects_prior(data::CBCData, v::Float64)
    p = n_params(data)
    P = Matrix{Float64}(I, p, p) .* v
    col = 1
    for (lv, values) in zip(data.levels, data.values)
        if !isempty(values)
            col += 1
            continue
        end
        k = length(lv)
        r = col:(col + k - 2)
        P[r, r] .= -v / k
        for i in r
            P[i, i] = (k - 1) / k * v
        end
        col += k - 1
    end
    return P
end

@inline function _task_loglik!(V::Vector{Float64}, beta::AbstractVector{Float64}, data::CBCData, t::Int)
    n = data.n_alts[t]
    X = data.X
    vmax = -Inf
    @inbounds for i in 1:n
        v = 0.0
        for p in eachindex(beta)
            v += X[p, i, t] * beta[p]
        end
        V[i] = v
        vmax = max(vmax, v)
    end
    s = 0.0
    @inbounds for i in 1:n
        s += exp(V[i] - vmax)
    end
    return @inbounds V[data.choice[t]] - (vmax + log(s))
end

function _resp_loglik!(V, beta, data::CBCData, h::Int)
    s = 0.0
    for t in data.resp_start[h]:data.resp_stop[h]
        s += _task_loglik!(V, beta, data, t)
    end
    return s
end

const RLH_STRIDE = 10
const ADAPT_INTERVAL = 100

function _run_chain(data::CBCData, s::NamedTuple, chain::Int, progress::Bool)
    rng = MersenneTwister(s.seed + chain * 1000)
    n = n_respondents(data)
    p = n_params(data)
    n_obs = [data.resp_stop[h] - data.resp_start[h] + 1 for h in 1:n]

    betas = [randn(rng, p) * 0.1 for _ in 1:n]
    mu = zeros(p)
    prior_cov = effects_prior(data, s.prior_variance)
    df_prior = p + s.df_offset
    scale_prior = (s.df_offset - 1.0) * prior_cov
    Sigma = copy(prior_cov)
    mean_prec = 1.0 / s.mean_prior_variance

    step = fill(0.1, n)
    accepted = zeros(Int, n)
    window = zeros(Int, n)
    ll = [NaN for _ in 1:n]

    n_stored = div(s.draws, s.thin)
    mu_draws = zeros(n_stored, p)
    sigma_draws = zeros(n_stored, div(p * (p + 1), 2))
    beta_sum = zeros(n, p)
    rlh_sum = zeros(n)
    rlh_count = zeros(Int, n)

    V = zeros(maximum(data.n_alts))
    z = zeros(p); noise = zeros(p); proposal = zeros(p)
    B = zeros(n, p); S = zeros(p, p)
    total = s.burnin + s.draws
    stored = 0
    next_report = 0.1

    for iter in 1:total
        L = cholesky(Symmetric(Sigma)).L

        # Lower level: one Metropolis step per respondent.
        for h in 1:n
            b = betas[h]
            isnan(ll[h]) && (ll[h] = _resp_loglik!(V, b, data, h))
            @. z = b - mu
            ldiv!(L, z)
            prior_cur = -0.5 * dot(z, z)
            randn!(rng, noise)
            mul!(proposal, L, noise)
            sh = step[h]
            @. proposal = b + sh * proposal
            ll_prop = _resp_loglik!(V, proposal, data, h)
            # z moves by sh * noise, so the proposal's log prior needs no second solve.
            prior_prop = prior_cur - sh * (dot(z, noise) + 0.5 * sh * dot(noise, noise))
            if log(rand(rng)) < (ll_prop + prior_prop) - (ll[h] + prior_cur)
                b .= proposal
                ll[h] = ll_prop
                accepted[h] += 1
                window[h] += 1
            end
        end

        if iter <= s.burnin && iter % ADAPT_INTERVAL == 0
            for h in 1:n
                rate = window[h] / ADAPT_INTERVAL
                if rate < s.target_accept - 0.05
                    step[h] = max(0.001, step[h] * 0.9)
                elseif rate > s.target_accept + 0.05
                    step[h] = min(2.0, step[h] * 1.1)
                end
                window[h] = 0
            end
        end

        # Upper level: mu | betas, Sigma, then Sigma | betas, mu.
        for h in 1:n, k in 1:p
            B[h, k] = betas[h][k]
        end
        post_prec = n + mean_prec
        m = vec(sum(B, dims = 1)) ./ post_prec
        randn!(rng, noise)
        mu = m + (L * noise) / sqrt(post_prec)
        B .-= mu'
        mul!(S, transpose(B), B)
        S .+= mean_prec .* (mu * mu')
        Sigma = rand(rng, InverseWishart(df_prior + n + 1, Matrix(Symmetric(scale_prior + S + 1e-6 * I))))

        if iter > s.burnin
            k = iter - s.burnin
            for h in 1:n
                beta_sum[h, :] .+= betas[h]
            end
            if (k - 1) % RLH_STRIDE == 0
                for h in 1:n
                    rlh_sum[h] += exp(ll[h] / n_obs[h])
                    rlh_count[h] += 1
                end
            end
            if k % s.thin == 0
                stored += 1
                mu_draws[stored, :] .= mu
                c = 0
                for i in 1:p, j in 1:i
                    c += 1
                    sigma_draws[stored, c] = Sigma[i, j]
                end
            end
        end

        if progress && iter / total >= next_report
            println("  chain $chain: $(round(Int, 100 * iter / total)) %")
            next_report += 0.1
        end
    end

    return (beta_sum = beta_sum, n_kept = s.draws, rlh_sum = rlh_sum, rlh_count = rlh_count,
            mu_draws = mu_draws, sigma_draws = sigma_draws,
            acceptance = sum(accepted) / (n * total))
end

import CSV
using ConjointHB
using DataFrames
using Random
using Statistics
using Test

const ATTRS = ["Color", "Window", "Capacity", "Power", "Price"]

# Simulated CBC data with known population means (logit scale, effects coded).
function simulate(; n = 150, tasks = 12, alts = 3, seed = 1)
    rng = MersenneTwister(seed)
    levels = [["a1", "a2", "a3"], ["b1", "b2"]]
    true_mean = [1.0, 0.0, -1.0, 0.6, -0.6]   # utilities per level, each attribute sums to 0
    none_u = -0.5
    rows = NamedTuple[]
    for r in 1:n
        u = true_mean .+ 0.5 .* randn(rng, 5)
        u[1:3] .-= mean(u[1:3]); u[4:5] .-= mean(u[4:5])
        for t in 1:tasks
            prods = [(rand(rng, 1:3), rand(rng, 1:2)) for _ in 1:alts]
            v = [u[a] + u[3 + b] for (a, b) in prods]
            push!(v, none_u)
            p = exp.(v) ./ sum(exp.(v))
            pick = findfirst(cumsum(p) .>= rand(rng))
            for (j, (a, b)) in enumerate(prods)
                push!(rows, (id = r, task = t, A = levels[1][a], B = levels[2][b], none = 0, choice = Int(j == pick)))
            end
            push!(rows, (id = r, task = t, A = "", B = "", none = 1, choice = Int(pick == alts + 1)))
        end
    end
    return DataFrame(rows), true_mean, none_u
end

@testset "ConjointHB" begin
    @testset "data and coding" begin
        df = airfryer()
        @test nrow(df) == 8000
        data = CBCData(df; attributes = ATTRS, none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
        @test ConjointHB.n_respondents(data) == 200
        @test ConjointHB.n_tasks(data) == 2000
        @test ConjointHB.n_params(data) == 3 + 1 + 2 + 2 + 3 + 1
        # first task of respondent 1: Sage green / No / 6.0 / 2,100 W / EUR 119, then the None row
        x = data.X[:, 1, 1]
        @test x[1:3] == [-1, -1, -1]    # Sage green = last (reference) Color level
        @test x[4] == -1                # Window "No" = last level
        @test x[end] == 0
        @test data.X[:, 4, 1] == [zeros(ConjointHB.n_params(data) - 1); 1.0]
        @test data.choice[1] == 2

        bad = copy(df); bad.choice[1] = 1
        @test_throws ArgumentError CBCData(bad; attributes = ATTRS, none = :none)
        @test_throws ArgumentError CBCData(df; attributes = ["Colour"], none = :none)
    end

    @testset "input and diagnostics safeguards" begin
        df = DataFrame(resp_id = [1,1,1], task = [1,1,1], A = ["a","b","a"],
                       choice = [1,2,0], none = [0,1,1])
        @test_throws ArgumentError CBCData(df; attributes = [:A])
        df.choice = [1,0,0]
        @test_throws ArgumentError CBCData(df; attributes = [:A], none = :none,
                                           levels = Dict(:A => ["a","b"]))
        @test_throws ArgumentError CBCData(df; attributes = [:A], levels = Dict(:A => ["a","b","a"]))
        @test_throws ArgumentError CBCData(df; attributes = [:A,:A])
        df.none = [0,0,missing]
        @test_throws ArgumentError CBCData(df; attributes = [:A], none = :none)
        d = CBCData(df; attributes = [:A])
        @test_throws ArgumentError hb(d; prior_variance = Inf)
        @test_throws ArgumentError hb(d; mean_prior_variance = NaN)
        f = hb(d; burnin = 20, draws = 40, progress = false)
        @test names(importances(f)) == ["resp_id","A"]
        @test importances(f).A[1] ≈ 100
        @test !("None" in names(partworths(f)))
        f.beta .= 0
        @test ismissing(importances(f).A[1])
        @test ismissing(summarize(f).importance[1])
        for chain in f.sigma_draws
            chain .= 1
        end
        @test isnan(diagnostics(f).rhat_max)
        @test isnan(diagnostics(f).ess_sigma_min)
    end

    @testset "individual output for all respondents" begin
        d = CBCData(airfryer(); attributes = ATTRS, none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
        f = hb(d; burnin = 100, draws = 100, progress = false)
        @test isfinite(diagnostics(f).ess_sigma_min)
        mktempdir() do dir
            paths = export_individual(f, dir)
            @test_throws ArgumentError export_individual(f, dir)
            @test export_individual(f, dir; overwrite = true) == paths
            raw, zc, imp = [CSV.read(path, DataFrame) for path in paths]
            @test raw.resp_id == zc.resp_id == imp.resp_id == collect(1:200)
            @test names(imp) == ["resp_id"; ATTRS]
            @test names(raw) == names(zc) == names(partworths(f))
            @test Matrix(raw) ≈ Matrix(partworths(f; scale = :raw))
            @test Matrix(zc) ≈ Matrix(partworths(f))
            @test raw.None ≈ f.beta[:, end]
            @test raw.rlh ≈ f.rlh
            ranges = hcat([begin
                u = Matrix(raw[:, [a * ": " * l for l in lv]])
                maximum(u; dims = 2) - minimum(u; dims = 2)
            end for (a, lv) in zip(d.attributes, d.levels)]...)
            @test Matrix(imp[:, ATTRS]) ≈ 100 .* ranges ./ sum(ranges; dims = 2)
            @test all(isapprox.(sum(Matrix(imp[:, ATTRS]); dims = 2), 100))
        end
    end

    @testset "effects prior gives every level the same variance" begin
        data = CBCData(airfryer(); attributes = ATTRS, none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
        P = ConjointHB.effects_prior(data, 4.0)
        # Color (4 levels): coded parameters get (k-1)/k * v = 3; the reference level,
        # minus the sum of the three, has variance sum(P[1:3, 1:3]), which must also be 3.
        @test P[1, 1] ≈ 3.0
        @test sum(P[1:3, 1:3]) ≈ 3.0
        @test P[end, end] ≈ 4.0
    end

    @testset "recovers known utilities" begin
        df, true_mean, none_u = simulate()
        data = CBCData(df; id = :id, attributes = ["A", "B"], none = :none,
                       levels = Dict("A" => ["a1", "a2", "a3"], "B" => ["b1", "b2"]))
        fit = hb(data; burnin = 3000, draws = 3000, seed = 7, progress = false)
        raw = partworths(fit; scale = :raw)
        est = [mean(raw[!, c]) for c in ["A: a1", "A: a2", "A: a3", "B: b1", "B: b2"]]
        @test maximum(abs.(est .- true_mean)) < 0.25
        @test abs(mean(raw.None) - none_u) < 0.25
        d = diagnostics(fit)
        @test d.rhat_max < 1.1
        @test d.rlh_mean > d.rlh_chance

        imp = importances(fit)
        @test all(abs.(sum(Matrix(imp[:, 2:end]), dims = 2) .- 100) .< 1e-9)
        zc = partworths(fit)
        ranges = [maximum(collect(zc[h, ["A: a1", "A: a2", "A: a3"]])) - minimum(collect(zc[h, ["A: a1", "A: a2", "A: a3"]])) +
                  maximum(collect(zc[h, ["B: b1", "B: b2"]])) - minimum(collect(zc[h, ["B: b1", "B: b2"]])) for h in 1:nrow(zc)]
        @test all(abs.(ranges ./ 2 .- 100) .< 1e-9)

        sh = shares(fit, [Dict("A" => "a1", "B" => "b1"), Dict("A" => "a3", "B" => "b2")])
        @test sum(sh.share) ≈ 100
        @test sh.share[1] > sh.share[2]
        @test_throws ArgumentError shares(fit, [Dict("A" => "a9", "B" => "b1")])

        s = summarize(fit)
        @test nrow(s) == 6
        @test ismissing(s.importance[end])
    end

    @testset "same seed, same result" begin
        df, _, _ = simulate(n = 40, tasks = 8)
        data = CBCData(df; id = :id, attributes = ["A", "B"], none = :none)
        f1 = hb(data; burnin = 400, draws = 400, seed = 3, progress = false)
        f2 = hb(data; burnin = 400, draws = 400, seed = 3, progress = false)
        @test f1.beta == f2.beta
        @test f1.rlh == f2.rlh
    end
end

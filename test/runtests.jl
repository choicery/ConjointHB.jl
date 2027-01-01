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

    @testset "linear coding, prior and parameter count" begin
        df = airfryer()
        lv = ConjointHB.AIRFRYER_LEVELS
        air(; kw...) = CBCData(df; attributes = ATTRS, none = :none, levels = lv, kw...)
        cat, lin = air(), air(linear = ["Price"])
        @test ConjointHB.n_params(cat) == 12
        @test ConjointHB.n_params(lin) == 10
        @test lin.values == [[], [], [], [], [59, 89, 119, 149]]
        @test lin.X[1:8, :, :] == cat.X[1:8, :, :]      # the other attributes keep their coding
        @test lin.X[10, :, :] == cat.X[12, :, :]        # None
        # task 1: EUR 119, EUR 89, EUR 119, None; mean 104, half range 45
        @test lin.X[9, :, 1] ≈ [15, -15, 15, 0] ./ 45
        @test occursin("linear: Price", string(lin))

        # Uneven steps: unweighted mean of the levels (29 / 6), half range 1.25.
        both = air(linear = ["Price", "Capacity"])
        @test ConjointHB.n_params(both) == 9
        code = Dict(l => (v - 29 / 6) / 1.25 for (l, v) in zip(lv["Capacity"], [3.5, 5.0, 6.0]))
        first_rows = df[1:3, :]
        @test both.X[5, 1:3, 1] ≈ [code[l] for l in first_rows.Capacity]

        P = ConjointHB.effects_prior(lin, 4.0)
        @test P[9, :] == [zeros(8); 4.0; 0.0]
        @test P[:, 9] == P[9, :]
        @test P[1:8, 1:8] == ConjointHB.effects_prior(cat, 4.0)[1:8, 1:8]

        # The same values from a list, a mapping in any order, symbols and a numeric column.
        prices = Dict("EUR 149" => 149, "EUR 59" => 59, "EUR 119" => 119, "EUR 89" => 89)
        @test air(linear = Dict("Price" => prices)).X == lin.X
        @test air(linear = Dict(:Price => nothing)).X == lin.X
        @test air(linear = [:Price]).X == lin.X
        num = copy(df)
        num.Price = [isempty(x) ? missing : parse(Int, x[5:end]) for x in df.Price]
        numeric = CBCData(num; attributes = ATTRS, none = :none, linear = ["Price"],
                          levels = Dict(k => v for (k, v) in lv if k != "Price"))
        @test numeric.X == lin.X
        @test numeric.levels[5] == ["59", "89", "119", "149"]

        power = Dict("1,500 W" => 1500, "1,800 W" => 1800, "2,100 W" => 2100)
        @test sort(unique(air(linear = Dict("Power" => power)).X[7, :, :])) ≈ [-1, 0, 1]
    end

    @testset "numbers in level names" begin
        number(text) = (r = ConjointHB._number_in_text(text); r === nothing ? nothing : r.value)
        for (text, value) in ("EUR 59" => 59, "3.5 liters" => 3.5, "\u20ac10.50" => 10.5, "100%" => 100,
                              "-5 degrees" => -5, "5-year warranty" => 5, "30 m\u00b2" => 30, "1500" => 1500)
            @test number(text) == value
        end
        for text in ("1,500 W", "1.500 W", "1,5 liters", "1 500 W", "10-20 km", "1/2 liter", "1\u00bd liters",
                     ".5 liters", "-\u20ac5", "EUR-5", "1.5.2", "1e6", "free", "")
            @test number(text) === nothing
        end
    end

    @testset "linear input errors" begin
        df = airfryer()
        air(linear; data = df, levels = ConjointHB.AIRFRYER_LEVELS) =
            CBCData(data; attributes = ATTRS, none = :none, levels = levels, linear = linear)
        message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
        prices = Dict("EUR 59" => 59, "EUR 89" => 89, "EUR 119" => 119, "EUR 149" => 149)
        @test occursin("unknown attribute \"Cost\"", message(() -> air(["Cost"])))
        @test occursin("\"1,500 W\" has no clear number", message(() -> air(["Power"])))
        @test occursin("has no clear number", message(() -> air(["Color"])))
        @test occursin("no numeric value for level \"EUR 59\"", message(() -> air(Dict("Price" => delete!(copy(prices), "EUR 59")))))
        @test occursin("unknown level \"EUR 99\"", message(() -> air(Dict("Price" => merge(prices, Dict("EUR 99" => 99))))))
        @test occursin("give the values as Dict", message(() -> air(Dict("Price" => [59, 89, 119, 149]))))
        for bad in (missing, "59")
            @test occursin("no numeric value", message(() -> air(Dict("Price" => merge(Dict{String, Any}(prices), Dict("EUR 59" => bad))))))
        end
        for bad in (Inf, NaN)
            @test occursin("must be finite", message(() -> air(Dict("Price" => merge(Dict{String, Any}(prices), Dict("EUR 59" => bad))))))
        end
        @test occursin("all values are equal", message(() -> air(Dict("Price" => Dict(k => 59 for k in keys(prices))))))

        small(x) = CBCData(DataFrame(resp_id = 1, task = [1, 1, 2, 2], x = x, choice = [1, 0, 0, 1]);
                           attributes = ["x"], linear = ["x"])
        @test small([1.5, 2.0, 4.0, 1.5]).X[1, :, 1] ≈ [-0.8, -0.4]
        @test occursin("missing value", message(() -> small([1, 2, missing, 3])))
        @test occursin("must be finite", message(() -> small([1.0, 2.0, Inf, 3.0])))
        @test occursin("must be finite", message(() -> small([1.0, 2.0, NaN, 3.0])))
        @test occursin("differ in more than the number", message(() -> small(["500 g", "1 kg", "500 g", "1 kg"])))
        @test small(["1 year", "2 years", "1 year", "2 years"]).values == [[1, 2]]
    end

    @testset "recovers a known slope, shares between levels" begin
        # Utility falls by 0.03 per euro on average; B is categorical.
        rng = MersenneTwister(5)
        price, none_u, slope = [59, 89, 119, 149], -0.5, -0.03
        rows = NamedTuple[]
        for r in 1:200
            s, b, n = slope + 0.01 * randn(rng), 0.6 + 0.4 * randn(rng), none_u + 0.5 * randn(rng)
            for t in 1:12
                prods = [(rand(rng, price), rand(rng, 1:2)) for _ in 1:3]
                v = [[s * (x - 104) + (k == 1 ? b : -b) for (x, k) in prods]; n]
                pick = argmax(v .- log.(-log.(rand(rng, 4))))
                for (j, (x, k)) in enumerate(prods)
                    push!(rows, (id = r, task = t, Price = "EUR $x", B = "b$k", none = 0, choice = Int(j == pick)))
                end
                push!(rows, (id = r, task = t, Price = "", B = "", none = 1, choice = Int(pick == 4)))
            end
        end
        data = CBCData(DataFrame(rows); id = :id, attributes = ["Price", "B"], none = :none, linear = ["Price"],
                       levels = Dict("Price" => ["EUR $x" for x in price], "B" => ["b1", "b2"]))
        fit = hb(data; burnin = 3000, draws = 3000, seed = 7, progress = false)
        @test size(fit.beta) == (200, 3)
        raw = partworths(fit; scale = :raw)
        est = (mean(raw[!, "Price: EUR 149"]) - mean(raw[!, "Price: EUR 59"])) / 90
        @test abs(est - slope) < 0.004
        @test abs(mean(raw[!, "B: b1"]) - 0.6) < 0.2
        @test raw[!, "Price: EUR 89"] .- raw[!, "Price: EUR 59"] ≈ raw[!, "Price: EUR 149"] .- raw[!, "Price: EUR 119"]
        @test all(isapprox.(sum(Matrix(importances(fit)[:, 2:3]); dims = 2), 100))

        market(x) = shares(fit, [Dict("Price" => x, "B" => "b1"), Dict("Price" => "EUR 119", "B" => "b2")]).share
        for x in price
            @test market(x) == market("EUR $x") == market(Float64(x))
        end
        # 99 lies on the line between 89 and 119: rebuild the shares by hand.
        u(name) = raw[!, name]
        u99 = u("Price: EUR 89") .+ (u("Price: EUR 119") .- u("Price: EUR 89")) .* (10 / 30)
        V = hcat(u99 .+ u("B: b1"), u("Price: EUR 119") .+ u("B: b2"), raw.None)
        P = exp.(V) ./ sum(exp.(V); dims = 2)
        @test market(99) ≈ 100 .* vec(mean(P; dims = 1))
        @test market(89)[1] > market(99)[1] > market(119)[1]
        @test shares(fit, [(Price = 99, B = "b1")]).share[1] > 0
        for bad in (58.9, 150, NaN, "EUR 99", "free")
            @test_throws ArgumentError market(bad)
        end
        @test_throws "outside the tested range from 59.0 to 149.0" market(150)
    end

    # Air fryer data, default settings, seed 42, saved with version 0.1.0 on Julia 1.12.
    # Older Julia versions draw other random numbers from the same seed, so the saved
    # values cannot be reproduced there.
    VERSION >= v"1.12" && @testset "results without linear match version 0.1.0" begin
        ref = CSV.read(joinpath(@__DIR__, "reference_v0.1.0.csv"), DataFrame)
        data = CBCData(airfryer(); attributes = ATTRS, none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
        fit = hb(data; progress = false)
        @test fit.data.ids == ref.resp_id
        @test maximum(abs.(fit.rlh .- ref.rlh)) < 1e-8
        @test maximum(abs.(fit.beta .- Matrix(ref[:, 3:end]))) < 1e-8
    end
end

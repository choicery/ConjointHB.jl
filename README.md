# ConjointHB.jl

Estimate individual part-worths and attribute importances from choice-based conjoint
(CBC) data in Julia. Fit a hierarchical Bayesian multinomial logit model with or
without a None alternative. Treat attributes as categorical or linear, export one row
per respondent and simulate product shares.

The sampler follows the CBC approach used in [Choicery](https://choicery.ai).
The included air fryer study has 200 simulated respondents, each completing
10 tasks with three products and a None option.

## Installation

Use Julia 1.10 or later. Install directly from GitHub in your active environment.

```julia
using Pkg
Pkg.add(url = "https://github.com/choicery/ConjointHB.jl")
```

## Quick start

```julia
using ConjointHB

data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
               none = :none, levels = ConjointHB.AIRFRYER_LEVELS)

fit = hb(data)            # 2 chains, 10,000 burn-in + 10,000 draws each
```

```
HBFit: 200 respondents, 2 chains x (10000 burn-in + 10000 draws)
  mean RLH 0.508 (chance 0.25), max R-hat 1.066, acceptance 32.9 %
```

This is a demonstration run. The maximum R-hat of 1.066 warrants more sampling
before drawing conclusions. See [Convergence](#convergence) below.

## Individual results

```julia
raw = partworths(fit; scale = :raw)
zc  = partworths(fit)
imp = importances(fit)

first(raw, 5)
first(zc, 5)
first(imp, 5)

files = export_individual(fit, "results/airfryer")
```

All three tables have one row per respondent, keyed by `resp_id` even when
the input ID column has another name. The example produces 200 rows per file.

| CSV file | Contents |
|---|---|
| `partworths_raw.csv` | ID, RLH and one utility per level on the logit scale, including the reference levels and the optional None constant |
| `partworths_zc.csv` | Same columns, with each respondent's utilities scaled so the average attribute range is 100 points |
| `importances.csv` | ID and each attribute's percentage of the respondent's total utility range |

For example, the first two respondents have different importance profiles
(percentages rounded to two decimals).

| resp_id | Color | Window | Capacity | Power | Price |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.24 | 10.25 | 18.56 | 16.69 | 43.26 |
| 2 | 5.85 | 10.11 | 25.11 | 24.71 | 34.22 |

For each attribute, the range is the highest minus the lowest part-worth.
Respondent 1's zero-centered Price utilities range from -109.96 (EUR 149)
to 106.33 (EUR 59). The range of 216.29 divided by the total range of 500
gives Price an importance of 43.26%. Percentages sum to 100 per person. None is
a separate alternative and does not enter the denominator. If all ranges are
zero, the percentages are undefined and exported as empty fields.

The export creates the directory and returns the three paths. To replace
existing files, pass `overwrite = true`. Keep respondent files private.

From a local checkout, run `julia --project=. -e "using Pkg; Pkg.instantiate()"`
once, then `julia --project=. -t 2 examples/airfryer.jl ../airfryer-results`.
Omit the directory to preview results without writing files.

## Sample summary and predictions

```julia
summarize(fit)
diagnostics(fit)
```

The summary reports means and standard deviations across respondents on the
zero-centered scale. Importance is averaged across respondents with defined values.

Part of `summarize(fit)`:

| attribute | level   | utility | sd   | importance |
|-----------|---------|--------:|-----:|-----------:|
| Price     | EUR 59     |   103.0 | 27.5 |       41.2 |
| Price     | EUR 89     |    37.5 | 23.4 |       41.2 |
| Price     | EUR 119    |   -37.9 | 22.9 |       41.2 |
| Price     | EUR 149    |  -102.6 | 26.4 |       41.2 |
| Power     | 1,500 W |   -43.8 | 20.8 |       16.3 |
| Power     | 1,800 W |    11.4 | 17.0 |       16.3 |
| Power     | 2,100 W |    32.4 | 18.8 |       16.3 |
| None      | None    |   -34.5 | 37.1 |            |

`shares` computes logit probabilities using each respondent's raw posterior
mean utilities, then averages probabilities across respondents. Results are
percentages. None competes by default when estimated. Pass `none = false` to exclude it.

```julia
shares(fit, [
    Dict("Color" => "Black", "Window" => "Yes", "Capacity" => "5.0 liters", "Power" => "1,800 W", "Price" => "EUR 89"),
    Dict("Color" => "Cream", "Window" => "No",  "Capacity" => "3.5 liters", "Power" => "1,500 W", "Price" => "EUR 59"),
])
```

The full example is in [`examples/airfryer.jl`](examples/airfryer.jl).

## Your own data

One row per alternative shown, in long format:

| resp_id | task | alt | Color | Window | ... | none | choice |
|--------:|-----:|----:|-------|--------|-----|-----:|-------:|
| 1       | 1    | 1   | Sage green | No | ... | 0 | 0 |
| 1       | 1    | 2   | Black | Yes    | ... | 0 | 1 |
| 1       | 1    | 3   | Cream | No     | ... | 0 | 0 |
| 1       | 1    | 4   |       |        |     | 1 | 0 |

- Each respondent-task pair needs at least two rows and exactly one `choice = 1`.
- Use 0/1 or false/true for all choice and None indicators. The `alt` column is optional.
- The `none` column marks the None alternative. Mark at most one row per task.
  If no None alternative was offered, omit both the column and the `none` keyword.
- Attribute levels can be text or numbers. Use `levels = Dict(...)` to set the order in
  which levels are listed. The last level is the effects-coding reference.
- Attributes are categorical by default. See [Linear attributes](#linear-attributes) for
  attributes with a linear effect.

```julia
using Pkg
Pkg.add(["CSV", "DataFrames"])  # once in your active environment
using ConjointHB, CSV, DataFrames
df = CSV.read("my_study.csv", DataFrame)
data = CBCData(df; attributes = ["Brand", "Size", "Price"], none = :none)
fit = hb(data; chains = 2, burnin = 20_000, draws = 20_000)
export_individual(fit, "results/my_study")
```

Start Julia with several threads (`julia -t 2`) to run the chains in parallel. The results
do not depend on the number of threads.

## Linear attributes

By default, every level gets its own utility. List an attribute in `linear` to estimate
one slope per respondent instead. This suits numeric attributes such as price, when
utility changes evenly with the value.

```julia
data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
               none = :none, levels = ConjointHB.AIRFRYER_LEVELS, linear = ["Price"])
fit = hb(data)
```

The model now has 10 parameters per respondent instead of 12. All results still show one
utility per level. For a linear attribute these utilities lie on a straight line.

| Price | Categorical | Linear |
|---|---:|---:|
| EUR 59 | 103.0 | 102.8 |
| EUR 89 | 37.5 | 34.3 |
| EUR 119 | -37.9 | -34.3 |
| EUR 149 | -102.6 | -102.8 |

**Values.** A numeric column is used as it is. In a text column, the number is read from
names such as `"EUR 59"` or `"3.5 liters"`. The name must contain one clear number with at
most two decimal places, and the text around it must be the same for all levels. A name
such as `"1,500 W"` or `"1.500 W"` raises an error because it can mean 1500 or 1.5. Set the
values by level name in that case. Their order does not matter.

```julia
data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
               none = :none, levels = ConjointHB.AIRFRYER_LEVELS,
               linear = Dict("Power" => Dict("1,500 W" => 1500, "1,800 W" => 1800, "2,100 W" => 2100)))
```

**Values between the levels.** `shares` also takes a number for a linear attribute, for
example `"Price" => 99`. Level names still work. A number outside the tested range raises
an error.

**When to use it.** Estimate the categorical model first and look at the level utilities.
In the air fryer data, Price is close to a straight line. Capacity is not: 5.0 liters is
preferred to both 3.5 and 6.0 liters, and a linear effect would hide that.

## Settings

These are the keywords of `hb`. The choice between categorical and linear belongs to the
data, so `linear` is a keyword of `CBCData`.

| Keyword | Default | Meaning |
|---|---:|---|
| `burnin` | 10,000 | Warm-up iterations per chain |
| `draws` | 10,000 | Posterior iterations per chain |
| `chains` | 2 | Independent chains |
| `thin` | 5 | Store every fifth population draw for diagnostics |
| `seed` | 42 | Base random seed |
| `prior_variance` | 4.0 | Prior covariance scale of the effects-coded coefficients, prior variance of a linear coefficient and of None |
| `df_offset` | 5 | Extra inverse-Wishart degrees of freedom |
| `mean_prior_variance` | 100.0 | Prior covariance multiplier for the population mean |
| `target_accept` | 0.30 | Target Metropolis acceptance rate during warm-up |
| `progress` | true | Print progress per chain |

## Convergence

For final inference, aim for at least four chains and R-hat below 1.01
([diagnostic guidance](https://mc-stan.org/learn-stan/diagnostics-warnings.html)).
Inspect the minimum bulk effective sample sizes for both the mean and covariance
blocks. An undefined diagnostic appears as `NaN`. Investigate it before using the fit.
Increase warm-up and sampling if needed, then check again.

```julia
longer_fit = hb(data; chains = 4, burnin = 20_000, draws = 40_000)
diagnostics(longer_fit)
```

## Model

For respondent *h* and task *t*, the probability of choosing alternative *j* is
multinomial logit with utilities `x_tj' beta_h`. Categorical attributes are effects coded.
A linear attribute has one coefficient for `(value - mean) / (range / 2)`, where mean and
range are taken over the levels. The None alternative has its own constant.

- Lower level: `beta_h ~ N(mu, Sigma)`, sampled with a random-walk Metropolis step whose
  proposal follows `Sigma`. The step size is tuned during burn-in toward an acceptance rate of 30 %.
- Upper level: Gibbs steps for `mu` (prior `N(0, 100 * Sigma)`) and `Sigma` (inverse Wishart
  with `n_params + 5` degrees of freedom).
- Prior covariance: each level of a K-level categorical attribute, including the reference, has
  variance `prior_variance * (K - 1) / K`. A linear coefficient and the None constant have
  variance `prior_variance`.
- Point estimates are posterior means over all post-burn-in iterations of all chains.
- Convergence: rank-normalized split R-hat and bulk effective sample size
  (Vehtari et al., 2021) for `mu` and `Sigma`.

See [Methodology](docs/methodology.md) for formulas and `?hb` for Julia help.

## Scope

Version 0.2 covers categorical and linear attributes with an optional None option. Not included:
sign constraints, covariates, dual-response None, best-worst CBC and MaxDiff.

## Citation

If you use ConjointHB in published work, please cite it (see [`CITATION.cff`](CITATION.cff)).

## References

- Rossi, P. E., Allenby, G. M., & McCulloch, R. (2005). *Bayesian statistics and marketing*. Wiley.
  https://doi.org/10.1002/0470863692
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization,
  folding, and localization: An improved R-hat for assessing convergence of MCMC.
  *Bayesian Analysis*, 16(2), 667-718. https://doi.org/10.1214/20-BA1221

## License

MIT. Contributions are welcome; support is not guaranteed.

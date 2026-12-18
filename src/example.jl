"""
    AIRFRYER_LEVELS

Level order of the air fryer example data, for `CBCData(...; levels = AIRFRYER_LEVELS)`.
"""
const AIRFRYER_LEVELS = Dict(
    "Color" => ["Black", "White", "Cream", "Sage green"],
    "Window" => ["Yes", "No"],
    "Capacity" => ["3.5 liters", "5.0 liters", "6.0 liters"],
    "Power" => ["1,500 W", "1,800 W", "2,100 W"],
    "Price" => ["EUR 59", "EUR 89", "EUR 119", "EUR 149"],
)

"""
    airfryer() -> DataFrame

Simulated air fryer study: 200 respondents, 10 choice tasks each, 3 products plus a
None option per task. Attributes: Color (4 levels), Window (2), Capacity (3), Power (3),
Price (4). The respondents are simulated, not real people.

Columns: `resp_id`, `task`, `alt`, the five attributes (empty on None rows), `none`, `choice`.

```julia
data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
               none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
```
"""
function airfryer()
    path = joinpath(pkgdir(@__MODULE__), "data", "airfryer.csv")
    cells, header = readdlm(path, ',', String; header = true)
    names = vec(String.(header))
    df = DataFrame([cells[:, j] for j in 1:size(cells, 2)], names)
    for c in ("resp_id", "task", "alt", "none", "choice")
        df[!, c] = parse.(Int, df[!, c])
    end
    return df
end

# Estimate the air fryer example and print the main results.
# Run from the package folder:  julia --project=. examples/airfryer.jl [output_directory]

using ConjointHB

data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
               none = :none, levels = ConjointHB.AIRFRYER_LEVELS)
println(data)

fit = hb(data)            # 2 chains, 10,000 burn-in + 10,000 draws each
println(fit)

println("\nIndividual part-worths (first five respondents, zero-centered diffs):")
show(stdout, MIME("text/plain"), first(partworths(fit), 5); allcols = true)
println("\n\nIndividual importances in percent (first five respondents):")
show(stdout, MIME("text/plain"), first(importances(fit), 5); allcols = true)
println()
if !isempty(ARGS)
    println("Individual CSV files: ", export_individual(fit, only(ARGS)))
end

println("\nPart-worths (zero-centered diffs) and importances:")
show(stdout, MIME("text/plain"), summarize(fit); allrows = true)

println("\n\nShares of preference for three products and None:")
products = Dict{String, Any}[
    Dict("Color" => "Black", "Window" => "Yes", "Capacity" => "5.0 liters", "Power" => "1,800 W", "Price" => "EUR 89"),
    Dict("Color" => "Cream", "Window" => "No",  "Capacity" => "3.5 liters", "Power" => "1,500 W", "Price" => "EUR 59"),
    Dict("Color" => "Sage green", "Window" => "Yes", "Capacity" => "6.0 liters", "Power" => "2,100 W", "Price" => "EUR 149"),
]
show(stdout, MIME("text/plain"), shares(fit, products))

# Price as a linear attribute: one slope per respondent instead of three coefficients.
linear_data = CBCData(airfryer(); attributes = ["Color", "Window", "Capacity", "Power", "Price"],
                      none = :none, levels = ConjointHB.AIRFRYER_LEVELS, linear = ["Price"])
println("\n\n", linear_data)
linear_fit = hb(linear_data)
println(linear_fit)

println("\nPart-worths and importances with a linear price:")
show(stdout, MIME("text/plain"), summarize(linear_fit); allrows = true)

println("\n\nShares of preference with the first product at 99 euros, a price between two levels:")
products[1] = merge(products[1], Dict("Price" => 99))
show(stdout, MIME("text/plain"), shares(linear_fit, products))
println()

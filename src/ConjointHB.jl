"""
    ConjointHB

Hierarchical Bayes (HB) estimation of multinomial logit models for
choice-based conjoint (CBC) data with categorical and linear attributes and an
optional "None" alternative.

Main entry points: [`CBCData`](@ref), [`hb`](@ref), [`partworths`](@ref),
[`importances`](@ref), [`summarize`](@ref), [`diagnostics`](@ref), [`shares`](@ref).
"""
module ConjointHB

import CSV
using DataFrames
using DelimitedFiles: readdlm
using Distributions: InverseWishart, Normal
using LinearAlgebra
using Random
using Statistics

export CBCData, HBFit, hb, partworths, importances, summarize, diagnostics, shares, airfryer, export_individual

include("data.jl")
include("sampler.jl")
include("diagnostics.jl")
include("results.jl")
include("example.jl")

end

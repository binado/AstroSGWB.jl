module InferenceImpl

using GWBackground
using GWBackground:
                    AbstractAverageMode,
                    AnalyticInclination,
                    CatalogInclination,
                    gaussian_bin_scale
using Distributions: Distributions, MvNormal
using LinearAlgebra: Diagonal
using Turing

include("forward.jl")
include("diagnostics.jl")
include("turing_model.jl")

export forward_model,
       gwbackground_importance_turing_model,
       gwbackground_turing_model,
       AbstractAverageMode,
       AnalyticInclination,
       CatalogInclination

end

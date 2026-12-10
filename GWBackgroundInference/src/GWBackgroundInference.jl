"""
    GWBackgroundInference

Turing/AdvancedHMC wrappers and sampling helpers for
astrophysical stochastic gravitational-wave background inference.

# The model

[`gwbackground_turing_model`](@ref) scores a `DiagonalGaussianLikelihood` or
`DenseGaussianLikelihood` against a caller-owned prior `@model` that declares every
hyperparameter, and records `total_merger_rate` and `importance_relative_ess` as `:=` sites.
Fixing a hyperparameter is Turing conditioning, `model | (; R₀ = fiducials.R₀)`.
Scoring a point is `Turing.logjoint(model, θ)`.
"""
module GWBackgroundInference

include("InferenceImpl.jl")
using .InferenceImpl: gwbackground_turing_model

export gwbackground_turing_model

end

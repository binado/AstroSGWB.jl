"""
    GWBackgroundInference

Gaussian pair-spectrum likelihoods and Turing/AdvancedHMC inference wrappers for
astrophysical stochastic gravitational-wave background models.

# Likelihoods

[`DiagonalGaussianLikelihood`](@ref) and [`DenseGaussianLikelihood`](@ref) score
[`AbstractBackgroundModel`](@ref) spectra against detector-pair cross powers without
requiring Turing to be loaded.

# Turing extension

Loading `Turing` activates [`gwbackground_turing_model`](@ref), which scores a
`DiagonalGaussianLikelihood` or `DenseGaussianLikelihood` against a caller-owned prior
`@model` that declares every hyperparameter, and records `total_merger_rate` and
`importance_relative_ess` as `:=` sites. Fixing a hyperparameter is Turing conditioning,
`model | (; R₀ = fiducials.R₀)`. Scoring a point is `Turing.logjoint(model, θ)`.
"""
module GWBackgroundInference

using LinearAlgebra
using GWBackground:
    GWBackground,
    AbstractBackgroundModel,
    CatalogModel,
    ForwardPass,
    NORMALIZED_ORF_SCALE,
    Network,
    SkySample,
    detector_pairs,
    forward,
    stokes_overlap_reduction_functions,
    intensity_second_moment,
    overlap_reduction_function,
    pair_cross_power_std,
    spectral_density
using GWDistributions: year_to_second

include("likelihood.jl")

"""
    gwbackground_turing_model(likelihood::AbstractGaussianLikelihood, prior_model)

Scores [`log_likelihood`](@ref) of a diagonal or dense pair-spectrum likelihood. `prior_model`
declares every hyperparameter the spectral model reads. Conditioning still fixes one:
`model | (; R₀ = fiducials.R₀)`. The model is evaluated once per point through
[`forward`](@ref), and its derived quantities (for a [`CatalogModel`](@ref),
`total_merger_rate` and `importance_relative_ess`) are recorded as `:=` sites.

Requires `Turing` to be loaded (implemented in `GWBackgroundInferenceTuringExt`).
"""
function gwbackground_turing_model end

export AbstractGaussianLikelihood,
    DiagonalGaussianLikelihood,
    DenseGaussianLikelihood,
    ForwardPass,
    forward,
    mean_cross_power,
    covariance,
    covariance_components,
    log_likelihood,
    amplitude_weights,
    amplitude_estimate,
    amplitude_variance,
    gwbackground_turing_model

end

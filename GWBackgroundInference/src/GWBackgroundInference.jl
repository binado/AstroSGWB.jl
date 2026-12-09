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

# Writing chains

[`NETCDF_PARAMETER_NAMES`](@ref) maps the Unicode hyperparameter names used everywhere in
Julia code and tests onto ASCII names **on netCDF write only**, so the files this
package produces carry the same variable names as the Python `astrogwb` stack's. Applying
it is [`rename_posterior_for_netcdf`](@ref), which lives in a package extension and requires
`FlexiChains` to be loaded. Callers then `convert_to_inference_data` + `to_netcdf`.
"""
module GWBackgroundInference

include("InferenceImpl.jl")
using .InferenceImpl: gwbackground_turing_model

export gwbackground_turing_model,
    NETCDF_PARAMETER_NAMES,
    rename_posterior_for_netcdf

include("netcdf_names.jl")
using .NetCDFNames: NETCDF_PARAMETER_NAMES

"""
    rename_posterior_for_netcdf(chain::FlexiChain) -> FlexiChain

Rename parameters through [`NETCDF_PARAMETER_NAMES`](@ref), immediately before
`InferenceObjects.convert_to_inference_data` + `to_netcdf`.

Unicode hyperparameter names (`Ωm`, `Ξ₀`, `γ`, …) stay put in Julia code and
tests, where they are the physics notation the rest of the repo reads in; only the written
file gets ASCII names, which is what makes a Julia netCDF and a Python `astrogwb` netCDF
diffable variable-for-variable. The live chain used for plots is left alone — rename a
copy at the file boundary.

Requires `FlexiChains` to be loaded (this method lives in a package extension).
"""
function rename_posterior_for_netcdf end

end

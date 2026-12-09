# The forward-pass interface between spectral models and likelihoods.

"""
Spectral background model. A subtype implements `spectral_density(model, Λ)`, the mean
one-sided strain spectral density in Hz⁻¹ on the model's frequency grid.
"""
abstract type AbstractBackgroundModel end

"""
    ForwardPass(spectral_density, intensity_second_moment, derived)

One model evaluation at a hyperparameter point. `intensity_second_moment` is `nothing`
unless the likelihood needs it. `derived` is a `NamedTuple` of quantities recorded alongside
the sample (`(;)` for models with none). Build one with [`forward`](@ref).
"""
struct ForwardPass{S <: AbstractVector, M <: Union{Nothing, AbstractMatrix}, D <: NamedTuple}
    spectral_density::S
    intensity_second_moment::M
    derived::D
end

# `merger_rate(z, Λ)` on every redshift node of a model. The rate is a scalar per node; the
# assertion rejects a vector-valued callable here rather than as a broadcasting error later.
_merger_rate(model::AbstractBackgroundModel, Λ::NamedTuple) =
    map(z -> model.merger_rate(z, Λ)::Real, model.redshift)

# Models without a second moment or derived quantities. A model that needs either defines
# its own method.
function _forward(
        model::AbstractBackgroundModel, Λ::NamedTuple, ::Val{false}; strict::Bool = true
    )
    return ForwardPass(spectral_density(model, Λ), nothing, (;))
end

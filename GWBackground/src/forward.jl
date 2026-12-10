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

# A model's `cosmology` maps `Λ` to an `AbstractCosmology`. A cosmology type is shorthand for
# building that type from `Λ`; `Fix1` keeps the type in the callable's type parameters, so
# the call stays type-stable (a bare `FlatLCDM` field would be a `UnionAll`).
_cosmology_map(C::Type{<:AbstractCosmology}) = Base.Fix1(cosmology, C)
_cosmology_map(f) = f

# The assertion rejects a callable that does not return a cosmology.
_cosmology(model::AbstractBackgroundModel, Λ::NamedTuple) =
    model.cosmology(Λ)::AbstractCosmology

# `merger_rate(z, Λ)` on every redshift node of a model. The rate is a scalar per node; the
# assertion rejects a vector-valued callable here rather than as a broadcasting error later.
_merger_rate(model::AbstractBackgroundModel, Λ::NamedTuple) =
    map(z -> model.merger_rate(z, Λ)::Real, model.redshift)

"""
    forward(model::AbstractBackgroundModel, Λ::NamedTuple, [need_second_moment::Val]; strict = true) -> ForwardPass

Evaluate `model` at `Λ` into a [`ForwardPass`](@ref). Models with an intensity second
moment (such as [`CatalogModel`](@ref)) accept `Val(false)` or `Val(true)` to compute the
second moment only when needed; the two-argument form defaults to `Val(false)`.
`strict = false` lets NaN or `+Inf` importance weights propagate so a sampler can reject
the point instead of throwing.
"""
forward(model::AbstractBackgroundModel, Λ::NamedTuple; strict::Bool = true) =
    forward(model, Λ, Val(false); strict)

function forward(
        model::AbstractBackgroundModel, Λ::NamedTuple, ::Val{false}; strict::Bool = true
    )
    return ForwardPass(spectral_density(model, Λ), nothing, (;))
end

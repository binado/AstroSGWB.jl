# Physical moments shared by spectral models and observations.

"""
Spectral background model. A subtype implements `spectral_density(model, Λ)`, the mean
one-sided strain spectral density in Hz⁻¹ on the model's frequency grid.
"""
abstract type AbstractBackgroundModel end

"""
    BackgroundMoments(spectral_density, intensity_second_moment, total_merger_rate)

Mean strain spectrum, raw intensity second moment per unit time and observer-frame
merger rate in Hz. Unavailable or unrequested quantities are `nothing`.
"""
struct BackgroundMoments{S <: AbstractVector, M <: Union{Nothing, AbstractMatrix}, R <: Union{Nothing, Real}}
    spectral_density::S
    intensity_second_moment::M
    total_merger_rate::R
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
    background_moments(model, Λ)

Evaluate the physical moments of a background model. Catalogs supply all three
fields. A spectrum-only model supplies just the mean spectral density.
"""
background_moments(model::AbstractBackgroundModel, Λ::NamedTuple) =
    BackgroundMoments(spectral_density(model, Λ), nothing, nothing)

# TEMPORARY SHIM. Delete this file when these names exist in
# packages/GWDistributions of GravitationalWaves.jl.
# https://github.com/binado/GravitationalWaves.jl/issues/73
#
# Upstream already has `madau_dickinson_rate` (Gpc⁻³ yr⁻¹), `InterpolatedDistribution`,
# `normalizer`, `MaxOfTwoUniforms`, and `AlignedSpinChiSimple`. This file only keeps
# the three gaps the BNS model and the population notebook still call:
# a source frame whose density is already events/s/Mpc³, a detector-frame table built
# from a caller-supplied volume array, and the ordered uniform mass-pair joint.
# `DEFAULT_Z_GRID` is an analysis default of this repo (256 nodes on [0, 20]), not an
# upstream gap.

"""
    DEFAULT_Z_GRID

Redshift integration grid used when a caller does not pass one: 256 uniformly spaced
points on [0, 20], starting at 0.
"""
const DEFAULT_Z_GRID = collect(LinRange(0.0, 20.0, 256))

"""Source-frame merger-rate model. Subtypes implement [`source_frame_distribution`](@ref)`(sf, z)`."""
abstract type AbstractSourceFrame end

Base.broadcastable(sf::AbstractSourceFrame) = Ref(sf)

"""
    madau_dickinson_source_frame_distribution(z; γ, κ, zpeak) -> Real

Madau–Dickinson shape with `ψ(0) = 1`. The denominator exponent is `γ + κ`.
`madau_dickinson_rate(z, γ, κ, zpeak, 1)` is the same value.
"""
function madau_dickinson_source_frame_distribution(
        z::Real;
        γ::Real,
        κ::Real,
        zpeak::Real
)
    return madau_dickinson_rate(z, γ, κ, zpeak, 1)
end

"""
    MadauDickinsonSourceFrame(; γ, κ, zpeak, R₀)

Madau–Dickinson source frame including the local rate `R₀` (Gpc⁻³ yr⁻¹).
[`source_frame_distribution`](@ref) returns events/s/Mpc³.
"""
struct MadauDickinsonSourceFrame{
    Tγ <: Real, Tκ <: Real, Tzpeak <: Real, TR₀ <: Real
} <: AbstractSourceFrame
    γ::Tγ
    κ::Tκ
    zpeak::Tzpeak
    R₀::TR₀
end

function MadauDickinsonSourceFrame(; γ::Real, κ::Real, zpeak::Real, R₀::Real)
    γ′, κ′, zpeak′, R₀′ = promote(γ, κ, zpeak, R₀)
    return MadauDickinsonSourceFrame(γ′, κ′, zpeak′, R₀′)
end

function source_frame_distribution(model::MadauDickinsonSourceFrame, z::Real)
    return (1.0e-9 / JULIAN_YEAR_SEC) *
           madau_dickinson_rate(z, model.γ, model.κ, model.zpeak, model.R₀)
end

"""
    RedshiftInterpolatedDistribution(sf, differential_comoving_volume, z_grid)

Detector-frame redshift density `dV_c/dz · ψ(z) / (1 + z)` on `z_grid`.
`differential_comoving_volume` is all-sky (the `4π` is already included) and is not
recomputed. When `sf` is a [`MadauDickinsonSourceFrame`](@ref), [`normalizer`](@ref)
is the merger rate in events/sec.
"""
struct RedshiftInterpolatedDistribution{D <: InterpolatedDistribution} <:
       ContinuousUnivariateDistribution
    dist::D
end

function RedshiftInterpolatedDistribution(
        sf::AbstractSourceFrame,
        differential_comoving_volume::AbstractVector{<:Real},
        z_grid::AbstractVector{<:Real}
)
    length(differential_comoving_volume) == length(z_grid) || throw(DimensionMismatch(
        "differential_comoving_volume and z_grid must have the same length"))
    z_grid_f = z_grid isa AbstractVector{Float64} ? z_grid : collect(Float64, z_grid)
    y = @. differential_comoving_volume *
           source_frame_distribution(sf, z_grid_f) / (1 + z_grid_f)
    return RedshiftInterpolatedDistribution(InterpolatedDistribution(z_grid_f, y))
end

normalizer(d::RedshiftInterpolatedDistribution) = normalizer(d.dist)
Base.minimum(d::RedshiftInterpolatedDistribution) = minimum(d.dist)
Base.maximum(d::RedshiftInterpolatedDistribution) = maximum(d.dist)
Base.eltype(d::RedshiftInterpolatedDistribution) = eltype(d.dist)

function Distributions.insupport(d::RedshiftInterpolatedDistribution, value::Real)
    return insupport(d.dist, value)
end

function Distributions.logpdf(d::RedshiftInterpolatedDistribution, value::Real)
    return logpdf(d.dist, value)
end

function Random.rand(rng::AbstractRNG, d::RedshiftInterpolatedDistribution)
    return rand(rng, d.dist)
end

"""Ordered component-mass law. Subtypes are length-2 distributions with `m1 >= m2`."""
abstract type AbstractMassPair <: ContinuousMultivariateDistribution end

"""
    OrderedUniformMassPair(; minimum_mass, mass_width)

Joint of an ordered pair of i.i.d. uniforms on `[minimum_mass, minimum_mass + mass_width]`.
On support the log density is `log(2) - 2 log(mass_width)`.
"""
struct OrderedUniformMassPair{T <: Real} <: AbstractMassPair
    minimum_mass::T
    mass_width::T
end

function OrderedUniformMassPair(; minimum_mass::Real, mass_width::Real)
    mass_width > 0 || throw(ArgumentError("mass_width must be positive"))
    T = promote_type(typeof(minimum_mass), typeof(mass_width))
    return OrderedUniformMassPair(T(minimum_mass), T(mass_width))
end

Base.length(::OrderedUniformMassPair) = 2
Base.size(::OrderedUniformMassPair) = (2,)
Base.eltype(::Type{<:OrderedUniformMassPair{T}}) where {T} = T
Base.eltype(d::OrderedUniformMassPair) = typeof(d.minimum_mass)

function Distributions.insupport(d::OrderedUniformMassPair, value::NTuple{2, <:Real})
    m1, m2 = value
    high = d.minimum_mass + d.mass_width
    return m1 >= m2 && m2 >= d.minimum_mass && m1 <= high
end

function Distributions.insupport(d::OrderedUniformMassPair, value::AbstractVector{<:Real})
    length(value) == 2 || return false
    return insupport(d, (value[1], value[2]))
end

function Distributions.logpdf(d::OrderedUniformMassPair, value::NTuple{2, <:Real})
    insupport(d, value) || return -Inf
    T = typeof(d.mass_width)
    return log(T(2)) - T(2) * log(d.mass_width)
end

function Distributions._logpdf(d::OrderedUniformMassPair, x::AbstractVector{<:Real})
    return logpdf(d, (x[1], x[2]))
end

function Random.rand(rng::AbstractRNG, d::OrderedUniformMassPair)
    T = typeof(d.minimum_mass)
    m1 = rand(rng, MaxOfTwoUniforms(d.minimum_mass, d.mass_width))
    m2 = d.minimum_mass + (m1 - d.minimum_mass) * rand(rng, T)
    return [m1, m2]
end

function Distributions._rand!(rng::AbstractRNG, d::OrderedUniformMassPair, x::AbstractVector{<:Real})
    length(x) == 2 || throw(ArgumentError("ordered mass pair expects length-2 output"))
    drawn = rand(rng, d)
    x[1] = drawn[1]
    x[2] = drawn[2]
    return x
end

"""
    OrderedGaussianMassPair(; mass_mean, mass_sigma)

Joint `2 φ(m1) φ(m2)` on `m1 >= m2`, with each component `Normal(mass_mean, mass_sigma)`.
The primary marginal is [`MaxOfTwoNormals`](@ref); the secondary is that normal truncated above by `m1`.
"""
struct OrderedGaussianMassPair{T <: Real} <: AbstractMassPair
    mass_mean::T
    mass_sigma::T
end

function OrderedGaussianMassPair(; mass_mean::Real, mass_sigma::Real)
    mass_sigma > 0 || throw(ArgumentError("mass_sigma must be positive"))
    T = promote_type(typeof(mass_mean), typeof(mass_sigma))
    return OrderedGaussianMassPair(T(mass_mean), T(mass_sigma))
end

Base.length(::OrderedGaussianMassPair) = 2
Base.size(::OrderedGaussianMassPair) = (2,)
Base.eltype(::Type{<:OrderedGaussianMassPair{T}}) where {T} = T
Base.eltype(d::OrderedGaussianMassPair) = typeof(d.mass_mean)

function Distributions.insupport(d::OrderedGaussianMassPair, value::NTuple{2, <:Real})
    m1, m2 = value
    return isfinite(m1) && isfinite(m2) && m1 >= m2
end

function Distributions.insupport(d::OrderedGaussianMassPair, value::AbstractVector{<:Real})
    length(value) == 2 || return false
    return insupport(d, (value[1], value[2]))
end

function Distributions.logpdf(d::OrderedGaussianMassPair, value::NTuple{2, <:Real})
    insupport(d, value) || return -Inf
    m1, m2 = value
    component = Normal(d.mass_mean, d.mass_sigma)
    return log(2) + logpdf(component, m1) + logpdf(component, m2)
end

function Distributions._logpdf(d::OrderedGaussianMassPair, x::AbstractVector{<:Real})
    return logpdf(d, (x[1], x[2]))
end

function Random.rand(rng::AbstractRNG, d::OrderedGaussianMassPair)
    component = Normal(d.mass_mean, d.mass_sigma)
    m1 = rand(rng, MaxOfTwoNormals(d.mass_mean, d.mass_sigma))
    m2 = rand(rng, Truncated(component, -Inf, m1))
    return [m1, m2]
end

function Distributions._rand!(rng::AbstractRNG, d::OrderedGaussianMassPair, x::AbstractVector{<:Real})
    length(x) == 2 || throw(ArgumentError("ordered mass pair expects length-2 output"))
    drawn = rand(rng, d)
    x[1] = drawn[1]
    x[2] = drawn[2]
    return x
end

"""
    UniformAlignedSpin(; maximum = 0.05)

Aligned spin `Uniform(-maximum, maximum)`. This is not `AlignedSpinChiSimple`.
"""
struct UniformAlignedSpin{T <: Real} <: ContinuousUnivariateDistribution
    maximum::T
end

function UniformAlignedSpin(; maximum::Real = 0.05)
    maximum > 0 || throw(ArgumentError("maximum must be positive"))
    return UniformAlignedSpin(maximum)
end

Base.minimum(d::UniformAlignedSpin) = -d.maximum
Base.maximum(d::UniformAlignedSpin) = d.maximum
Base.eltype(::Type{<:UniformAlignedSpin{T}}) where {T} = T

function Distributions.insupport(d::UniformAlignedSpin, value::Real)
    return -d.maximum <= value <= d.maximum
end

function Distributions.logpdf(d::UniformAlignedSpin, value::Real)
    insupport(d, value) || return -Inf
    return -log(2 * d.maximum)
end

function Random.rand(rng::AbstractRNG, d::UniformAlignedSpin)
    return -d.maximum + 2 * d.maximum * rand(rng)
end

"""
    UniformTidal(; maximum = 2000)

Tidal deformability `Uniform(0, maximum)`.
"""
struct UniformTidal{T <: Real} <: ContinuousUnivariateDistribution
    maximum::T
end

function UniformTidal(; maximum::Real = 2000.0)
    maximum > 0 || throw(ArgumentError("maximum must be positive"))
    return UniformTidal(maximum)
end

Base.minimum(::UniformTidal) = 0.0
Base.maximum(d::UniformTidal) = d.maximum
Base.eltype(::Type{<:UniformTidal{T}}) where {T} = T

function Distributions.insupport(d::UniformTidal, value::Real)
    return 0 <= value <= d.maximum
end

function Distributions.logpdf(d::UniformTidal, value::Real)
    insupport(d, value) || return -Inf
    return -log(d.maximum)
end

function Random.rand(rng::AbstractRNG, d::UniformTidal)
    return d.maximum * rand(rng)
end

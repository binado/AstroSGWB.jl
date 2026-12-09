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

const BNS_MASS_LOW = 1.1
const BNS_MASS_HIGH = 2.5

"""
    OrderedUniformSourceMassPair(; low = 1.1, high = 2.5)

Joint distribution of an ordered pair drawn i.i.d. from `Uniform(low, high)`, stored
`(m1, m2)` with `m1 >= m2`. On support the log density is `log(2) - 2 log(high - low)`.
"""
struct OrderedUniformSourceMassPair{T <: Real} <: ContinuousMultivariateDistribution
    low::T
    high::T
end

function OrderedUniformSourceMassPair(;
        low::Real = BNS_MASS_LOW,
        high::Real = BNS_MASS_HIGH
)
    low < high || throw(ArgumentError("low must be smaller than high"))
    T = promote_type(typeof(low), typeof(high))
    return OrderedUniformSourceMassPair(T(low), T(high))
end

Base.length(::OrderedUniformSourceMassPair) = 2
Base.size(::OrderedUniformSourceMassPair) = (2,)
Base.eltype(::Type{<:OrderedUniformSourceMassPair{T}}) where {T} = T
Base.eltype(d::OrderedUniformSourceMassPair) = typeof(d.low)

function Distributions.insupport(d::OrderedUniformSourceMassPair, value::NTuple{2, <:Real})
    m1, m2 = value
    return m1 >= m2 && m2 >= d.low && m1 <= d.high
end

function Distributions.insupport(
        d::OrderedUniformSourceMassPair,
        value::AbstractVector{<:Real}
)
    length(value) == 2 || return false
    return insupport(d, (value[1], value[2]))
end

function Distributions.logpdf(d::OrderedUniformSourceMassPair, value::NTuple{2, <:Real})
    insupport(d, value) || return -Inf
    T = typeof(d.low)
    return log(T(2)) - T(2) * log(d.high - d.low)
end

function Distributions._logpdf(
        d::OrderedUniformSourceMassPair,
        x::AbstractVector{<:Real}
)
    return logpdf(d, (x[1], x[2]))
end

function Random.rand(rng::AbstractRNG, d::OrderedUniformSourceMassPair)
    T = typeof(d.low)
    span = d.high - d.low
    x = d.low + span * rand(rng, T)
    y = d.low + span * rand(rng, T)
    return x >= y ? [x, y] : [y, x]
end

function Distributions._rand!(
        rng::AbstractRNG,
        d::OrderedUniformSourceMassPair,
        x::AbstractVector{<:Real}
)
    length(x) == 2 || throw(ArgumentError("ordered mass pair expects length-2 output"))
    T = typeof(d.low)
    span = d.high - d.low
    a = d.low + span * rand(rng, T)
    b = d.low + span * rand(rng, T)
    if a >= b
        x[1] = a
        x[2] = b
    else
        x[1] = b
        x[2] = a
    end
    return x
end

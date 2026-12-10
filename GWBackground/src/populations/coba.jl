"""
    COBA(mass; maximum_aligned_spin=0.05, maximum_tidal_deformability=2000)
    COBA(M, Λ; maximum_aligned_spin=0.05, maximum_tidal_deformability=2000)

Source-frame intrinsic population: a source-mass pair law `mass`
([`OrderedUniformSourceMassPair`](@ref) or [`OrderedGaussianMassPair`](@ref)), two
[`UniformAlignedSpin`](@ref) components, two [`UniformTidal`](@ref) components, and an
isotropic [`UniformCosine`](@ref) inclination. Redshift is not part of this law.
"""
struct COBA{M <: GWDistributions.SourceMassPairDistribution, S, T, I} <: AbstractPopulation
    mass::M
    spin::S
    tide::T
    inclination::I
end

function COBA(
        mass::GWDistributions.SourceMassPairDistribution;
        maximum_aligned_spin::Real = 0.05,
        maximum_tidal_deformability::Real = 2000.0
    )
    maximum_aligned_spin > 0 ||
        throw(ArgumentError("maximum_aligned_spin must be positive"))
    maximum_tidal_deformability > 0 ||
        throw(ArgumentError("maximum_tidal_deformability must be positive"))
    spin = UniformAlignedSpin(; a_max = Float64(maximum_aligned_spin))
    tide = UniformTidal(; lambda_max = Float64(maximum_tidal_deformability))
    return COBA(mass, spin, tide, UniformCosine())
end

function COBA(
        ::Type{M},
        Λ::NamedTuple;
        maximum_aligned_spin::Real = 0.05,
        maximum_tidal_deformability::Real = 2000.0
    ) where {M <: GWDistributions.SourceMassPairDistribution}
    return COBA(_mass_law(M, Λ); maximum_aligned_spin, maximum_tidal_deformability)
end

const COBA_SITES = (
    :source_frame_mass_1,
    :source_frame_mass_2,
    :spin_1z,
    :spin_2z,
    :lambda_1,
    :lambda_2,
    :inclination,
)

function _mass_law(::Type{OrderedUniformSourceMassPair}, Λ::NamedTuple)
    return OrderedUniformSourceMassPair(; low = Λ.low, high = Λ.high)
end

function _mass_law(::Type{OrderedGaussianMassPair}, Λ::NamedTuple)
    return OrderedGaussianMassPair(; mass_mean = Λ.mass_mean, mass_sigma = Λ.mass_sigma)
end

function population_components(pop::COBA)
    return (
        (:source_frame_mass_1, :source_frame_mass_2) => pop.mass,
        :spin_1z => pop.spin,
        :spin_2z => pop.spin,
        :lambda_1 => pop.tide,
        :lambda_2 => pop.tide,
        :inclination => pop.inclination,
    )
end

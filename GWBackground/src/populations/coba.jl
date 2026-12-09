"""
    COBA(mass; maximum_aligned_spin=0.05, maximum_tidal_deformability=2000)
    COBA(M, Λ; maximum_aligned_spin=0.05, maximum_tidal_deformability=2000)

Source-frame intrinsic population: a source-mass pair law `mass`
([`OrderedUniformSourceMassPair`](@ref) or [`OrderedGaussianMassPair`](@ref)), two
[`UniformAlignedSpin`](@ref) components, two [`UniformTidal`](@ref) components, and an
isotropic [`UniformCosine`](@ref) inclination. Redshift is not part of this law.
"""
struct COBA{M <: GWDistributions.SourceMassPairDistribution, S, T, I}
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

"""
    rand([rng], pop::COBA, n) -> NamedTuple

`n` independent draws. Columns are the COBA sites.
"""
function Random.rand(rng::AbstractRNG, pop::COBA, n::Integer)
    n >= 0 || throw(ArgumentError("n must be non-negative"))
    m1 = Vector{Float64}(undef, n)
    m2 = Vector{Float64}(undef, n)
    for i in 1:n
        pair = rand(rng, pop.mass)
        m1[i] = pair[1]
        m2[i] = pair[2]
    end
    return (
        source_frame_mass_1 = m1,
        source_frame_mass_2 = m2,
        spin_1z = rand(rng, pop.spin, n),
        spin_2z = rand(rng, pop.spin, n),
        lambda_1 = rand(rng, pop.tide, n),
        lambda_2 = rand(rng, pop.tide, n),
        inclination = rand(rng, pop.inclination, n),
    )
end

function Random.rand(pop::COBA, n::Integer)
    return rand(Random.default_rng(), pop, n)
end

const _COBA_MASS_SITES = (:source_frame_mass_1, :source_frame_mass_2)

"""
    logpdf(pop::COBA, samples; sites=COBA_SITES) -> Vector

Sum of log densities of the requested sites. The two mass columns are one joint, scored once
when either mass site is requested. A sample outside a requested site contributes `-Inf`.
"""
function Distributions.logpdf(
        pop::COBA,
        samples::NamedTuple;
        sites::Tuple = COBA_SITES
    )
    n = _coba_sample_count(samples, sites)
    mass = if any(in(sites), _COBA_MASS_SITES)
        m1 = samples.source_frame_mass_1
        m2 = samples.source_frame_mass_2
        ([logpdf(pop.mass, (m1[i], m2[i])) for i in 1:n],)
    else
        ()
    end
    marginals = (
        logpdf.(Ref(law), samples[site]) for (site, law) in _coba_marginals(pop)
            if site in sites
    )
    return reduce(+, Iterators.flatten((mass, marginals)); init = zeros(Float64, n))
end

# Independent one-column sites and their laws, in `COBA_SITES` order.
function _coba_marginals(pop::COBA)
    return (
        :spin_1z => pop.spin,
        :spin_2z => pop.spin,
        :lambda_1 => pop.tide,
        :lambda_2 => pop.tide,
        :inclination => pop.inclination,
    )
end

# `COBA`'s two mass sites are one joint, so a request for either needs both columns.
function _coba_required_columns(sites)
    needed = Symbol[]
    for site in sites
        append!(needed, site in _COBA_MASS_SITES ? _COBA_MASS_SITES : (site,))
    end
    return unique(needed)
end

function _coba_sample_count(samples::NamedTuple, sites)
    needed = _coba_required_columns(sites)
    isempty(needed) && throw(ArgumentError("sites must name at least one COBA site"))
    missing_sites = filter(site -> !haskey(samples, site), needed)
    isempty(missing_sites) || throw(
        ArgumentError(
            "samples are missing requested COBA sites: $(join(missing_sites, ", "))"
        )
    )
    lengths = unique(length(getfield(samples, site)) for site in needed)
    length(lengths) == 1 || throw(
        DimensionMismatch(
            "requested COBA site columns have different lengths: $(sort(lengths))"
        )
    )
    return only(lengths)
end

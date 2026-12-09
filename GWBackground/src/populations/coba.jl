"""
    COBA{M}(; maximum_aligned_spin=0.05, maximum_tidal_deformability=2000)

Source-frame intrinsic population: a source-mass pair law `M`
([`OrderedUniformSourceMassPair`](@ref) or [`OrderedGaussianMassPair`](@ref)), two
[`UniformAlignedSpin`](@ref) components, two [`UniformTidal`](@ref) components, and an
isotropic [`UniformCosine`](@ref) inclination. Redshift is not part of this law.
"""
struct COBA{M <: GWDistributions.SourceMassPairDistribution}
    maximum_aligned_spin::Float64
    maximum_tidal_deformability::Float64
end

function COBA{M}(;
        maximum_aligned_spin::Real = 0.05,
        maximum_tidal_deformability::Real = 2000.0
) where {M <: GWDistributions.SourceMassPairDistribution}
    maximum_aligned_spin > 0 ||
        throw(ArgumentError("maximum_aligned_spin must be positive"))
    maximum_tidal_deformability > 0 ||
        throw(ArgumentError("maximum_tidal_deformability must be positive"))
    return COBA{M}(Float64(maximum_aligned_spin), Float64(maximum_tidal_deformability))
end

const COBA_SITES = (
    :source_frame_mass_1,
    :source_frame_mass_2,
    :spin_1z,
    :spin_2z,
    :lambda_1,
    :lambda_2,
    :inclination
)

function _mass_law(::Type{OrderedUniformSourceMassPair}, Λ::NamedTuple)
    return OrderedUniformSourceMassPair(; low = Λ.low, high = Λ.high)
end

function _mass_law(::Type{OrderedGaussianMassPair}, Λ::NamedTuple)
    return OrderedGaussianMassPair(; mass_mean = Λ.mass_mean, mass_sigma = Λ.mass_sigma)
end

"""
    rand([rng], pop::COBA, Λ, n) -> NamedTuple

`n` independent draws. Columns are the COBA sites. `Λ` carries the mass-law hyperparameters.
"""
function Random.rand(rng::AbstractRNG, pop::COBA{M}, Λ::NamedTuple, n::Integer) where {M}
    n >= 0 || throw(ArgumentError("n must be non-negative"))
    mass = _mass_law(M, Λ)
    spin = UniformAlignedSpin(; a_max = pop.maximum_aligned_spin)
    tide = UniformTidal(; lambda_max = pop.maximum_tidal_deformability)
    inclination = UniformCosine()
    m1 = Vector{Float64}(undef, n)
    m2 = Vector{Float64}(undef, n)
    for i in 1:n
        pair = rand(rng, mass)
        m1[i] = pair[1]
        m2[i] = pair[2]
    end
    return (
        source_frame_mass_1 = m1,
        source_frame_mass_2 = m2,
        spin_1z = rand(rng, spin, n),
        spin_2z = rand(rng, spin, n),
        lambda_1 = rand(rng, tide, n),
        lambda_2 = rand(rng, tide, n),
        inclination = rand(rng, inclination, n)
    )
end

function Random.rand(pop::COBA, Λ::NamedTuple, n::Integer)
    return rand(Random.default_rng(), pop, Λ, n)
end

"""
    logpdf(pop::COBA, Λ, samples; sites=COBA_SITES) -> Vector

Sum of log densities of the requested sites. The two mass columns are one joint, scored once
when either mass site is requested. A sample outside a requested site contributes `-Inf`.
"""
function Distributions.logpdf(
        pop::COBA{M},
        Λ::NamedTuple,
        samples::NamedTuple;
        sites::Tuple = COBA_SITES
) where {M}
    n = _coba_sample_count(samples, sites)
    out = zeros(Float64, n)
    mass_sites = (:source_frame_mass_1, :source_frame_mass_2)
    if any(site -> site in sites, mass_sites)
        law = _mass_law(M, Λ)
        m1 = samples.source_frame_mass_1
        m2 = samples.source_frame_mass_2
        for i in 1:n
            out[i] += logpdf(law, (m1[i], m2[i]))
        end
    end
    if :spin_1z in sites || :spin_2z in sites
        spin = UniformAlignedSpin(; a_max = pop.maximum_aligned_spin)
        :spin_1z in sites && (out .+= logpdf.(Ref(spin), samples.spin_1z))
        :spin_2z in sites && (out .+= logpdf.(Ref(spin), samples.spin_2z))
    end
    if :lambda_1 in sites || :lambda_2 in sites
        tide = UniformTidal(; lambda_max = pop.maximum_tidal_deformability)
        :lambda_1 in sites && (out .+= logpdf.(Ref(tide), samples.lambda_1))
        :lambda_2 in sites && (out .+= logpdf.(Ref(tide), samples.lambda_2))
    end
    if :inclination in sites
        out .+= logpdf.(Ref(UniformCosine()), samples.inclination)
    end
    return out
end

function _coba_sample_count(samples::NamedTuple, sites)
    for site in sites
        haskey(samples, site) && return length(getfield(samples, site))
    end
    throw(ArgumentError("samples have none of the requested sites"))
end

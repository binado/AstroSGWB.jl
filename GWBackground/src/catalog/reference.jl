# Reference-catalog spectrum. The redshift integral is Gauss–Legendre in the scale
# factor, and the intensity is rescaled in log frequency from a face-on catalog.

"""Kish effective sample size as a fraction of the draw count."""
function relative_ess(log_weights::AbstractVector{<:Real})
    isempty(log_weights) && throw(ArgumentError("log_weights must not be empty"))
    offset = maximum(log_weights)
    weights = exp.(log_weights .- offset)
    return sum(weights)^2 / (length(log_weights) * sum(abs2, weights))
end

"""
    ReferenceCatalog

Face-on intensities at one reference redshift and gravitational-wave luminosity
distance. `intensity` is `(nfreq, nsources)`.
"""
struct ReferenceCatalog
    frequencies::Vector{Float64}
    intensity::Matrix{Float64}
    intrinsic::NamedTuple
    proposal_log_prob::Vector{Float64}
    reference_redshift::Float64
    reference_distance::Float64
end

function ReferenceCatalog(;
        frequencies,
        intensity,
        intrinsic::NamedTuple,
        proposal_log_prob,
        reference_redshift::Real,
        reference_distance::Real
)
    frequencies = Float64.(collect(frequencies))
    intensity = Float64.(intensity)
    proposal_log_prob = Float64.(collect(proposal_log_prob))
    issorted(frequencies) && all(>(0), frequencies) ||
        throw(ArgumentError("reference frequencies must be positive and increasing"))
    size(intensity, 1) == length(frequencies) ||
        throw(DimensionMismatch("intensity rows must match the frequency grid"))
    nsource = size(intensity, 2)
    length(proposal_log_prob) == nsource ||
        throw(DimensionMismatch("proposal_log_prob must have one entry per source"))
    for values in intrinsic
        length(values) == nsource ||
            throw(DimensionMismatch("intrinsic columns must have one entry per source"))
    end
    reference_redshift >= 0 ||
        throw(ArgumentError("reference_redshift must be non-negative"))
    reference_distance > 0 || throw(ArgumentError("reference_distance must be positive"))
    return ReferenceCatalog(
        frequencies, intensity, intrinsic, proposal_log_prob,
        Float64(reference_redshift), Float64(reference_distance)
    )
end

"""
    ReferenceCatalog(frequencies, generator, samples; kwargs...)

Generate face-on intensities with `polarization_power`. `samples` holds the
intrinsic columns. The waveforms sit at `reference_redshift`, at the
gravitational-wave luminosity distance `Ξ(z) d_L(z)`.
"""
function ReferenceCatalog(
        frequencies::AbstractRange{Float64},
        generator::AbstractWaveformGenerator,
        samples::NamedTuple;
        proposal_log_prob,
        reference_redshift::Real,
        cosmology::AbstractCosmology,
        Ξ₀::Real = 1.0,
        Ξₙ::Real = 0.0
)
    nsource = length(first(samples))
    distance = luminosity_distance(cosmology, reference_redshift) *
               _distance_ratio(reference_redshift, Ξ₀, Ξₙ)
    sources = map(1:nsource) do index
        source = NamedTuple{keys(samples)}(ntuple(k -> samples[k][index], length(samples)))
        return merge(source, (; luminosity_distance = distance, theta_jn = 0.0))
    end
    return ReferenceCatalog(;
        frequencies = collect(frequencies),
        intensity = polarization_power(frequencies, sources, generator),
        intrinsic = samples,
        proposal_log_prob,
        reference_redshift,
        reference_distance = distance
    )
end

function _distance_ratio(redshift::Real, Ξ₀::Real, Ξₙ::Real)
    return Ξ₀ + (1 - Ξ₀) / (1 + redshift)^Ξₙ
end

"""`Ξ(z) = Ξ₀ + (1 − Ξ₀) / (1 + z)^Ξₙ`, or one when the hyperparameters omit `Ξ₀`."""
function propagation_distance_ratio(redshift::AbstractVector{<:Real}, Λ::NamedTuple)
    haskey(Λ, :Ξ₀) || return ones(length(redshift))
    return [_distance_ratio(z, Λ.Ξ₀, Λ.Ξₙ) for z in redshift]
end

"""
    phinney_kernel(redshift, merger_rate, distance_ratio, cosmology, reference_distance)

`K(z)` in mergers per second per unit redshift. `merger_rate` is the source-frame
rate density in Gpc⁻³ yr⁻¹.
"""
function phinney_kernel(
        redshift::AbstractVector{<:Real},
        merger_rate::AbstractVector{<:Real},
        distance_ratio::AbstractVector{<:Real},
        cosmology::AbstractCosmology,
        reference_distance::Real
)
    prefactor = 1.0e-9 / SECONDS_PER_YEAR * 4π * hubble_distance(cosmology) *
                reference_distance^2
    return [prefactor * merger_rate[i] / (
                (1 + redshift[i])^3 * E(cosmology, redshift[i]) * distance_ratio[i]^2
            ) for i in eachindex(redshift)]
end

function _scale_factor_quadrature(minimum_redshift, maximum_redshift, n_nodes)
    n_nodes > 0 || throw(ArgumentError("num_redshift_nodes must be positive"))
    0 <= minimum_redshift < maximum_redshift ||
        throw(ArgumentError("redshift bounds must satisfy 0 <= minimum < maximum"))
    lower = 1 / (1 + maximum_redshift)
    upper = 1 / (1 + minimum_redshift)
    nodes, weights = gausslegendre(n_nodes)
    midpoint = (upper + lower) / 2
    half = (upper - lower) / 2
    scale = reverse(midpoint .+ half .* nodes)
    quadrature = reverse(half .* weights)
    redshift = @. 1 / scale - 1
    return redshift, quadrature ./ scale .^ 2
end

function _interpolate(query::Real, reference::AbstractVector{<:Real}, values::AbstractVector{<:Real})
    query > reference[end] && return zero(eltype(values))
    index = clamp(searchsortedlast(reference, query), 1, length(reference) - 1)
    span = reference[index + 1] - reference[index]
    fraction = clamp((query - reference[index]) / span, 0.0, 1.0)
    return (1 - fraction) * values[index] + fraction * values[index + 1]
end

"""
    CatalogModel

Spectral density of a [`ReferenceCatalog`](@ref) on an observed frequency grid.
`merger_rate(redshift, Λ)` returns the source-frame rate density in Gpc⁻³ yr⁻¹.
`log_prob(intrinsic, Λ)` returns one target log density per draw. Omit it when
the target is the proposal (`target_matches_proposal = true`).
"""
struct CatalogModel{R, L}
    intensity::Matrix{Float64}
    intrinsic::NamedTuple
    proposal_log_prob::Vector{Float64}
    log_reference_frequencies::Vector{Float64}
    query_log_frequencies::Matrix{Float64}
    amplitude::Vector{Float64}
    redshift::Vector{Float64}
    redshift_weights::Vector{Float64}
    reference_distance::Float64
    merger_rate::R
    log_prob::L
end

function CatalogModel(
        catalog::ReferenceCatalog;
        frequencies,
        num_redshift_nodes::Integer,
        merger_rate,
        minimum_redshift::Real,
        maximum_redshift::Real,
        log_prob = nothing,
        target_matches_proposal::Bool = false
)
    target_matches_proposal == (log_prob === nothing) ||
        throw(ArgumentError("pass either log_prob or target_matches_proposal=true"))
    minimum_redshift >= catalog.reference_redshift || throw(ArgumentError(
        "the window's lower edge is below the catalog reference redshift"))
    redshift, weights = _scale_factor_quadrature(
        minimum_redshift, maximum_redshift, num_redshift_nodes)
    scale = @. (1 + redshift) / (1 + catalog.reference_redshift)
    observed = Float64.(collect(frequencies))
    query = log.(observed) .+ log.(scale)'
    return CatalogModel(
        catalog.intensity,
        catalog.intrinsic,
        catalog.proposal_log_prob,
        log.(catalog.frequencies),
        query,
        scale .^ 4,
        redshift,
        weights,
        catalog.reference_distance,
        merger_rate,
        log_prob
    )
end

function _log_weights(model::CatalogModel, Λ::NamedTuple)
    model.log_prob === nothing && return zeros(length(model.proposal_log_prob))
    return model.log_prob(model.intrinsic, Λ) .- model.proposal_log_prob
end

function _cosmology(Λ::NamedTuple)
    return FlatLCDM(Λ.H0, Λ.Ωm)
end

function _shared(model::CatalogModel, Λ::NamedTuple)
    cosmology = _cosmology(Λ)
    rate = model.merger_rate(model.redshift, Λ)
    ratio = propagation_distance_ratio(model.redshift, Λ)
    kernel = model.redshift_weights .* phinney_kernel(
        model.redshift, rate, ratio, cosmology, model.reference_distance)
    volume = [4π * comoving_volume_element(cosmology, z) for z in model.redshift]
    differential = @. 1.0e-9 * rate * volume / ((1 + model.redshift) * SECONDS_PER_YEAR)
    total_rate = sum(model.redshift_weights .* differential)
    return (; log_weights = _log_weights(model, Λ), kernel, ratio, cosmology, total_rate)
end

function _mean_intensity(model::CatalogModel, log_weights)
    weights = exp.(log_weights) ./ length(log_weights)
    return model.intensity * weights
end

function _node_intensity(model::CatalogModel, mean_intensity)
    # `mean_intensity` is dual-valued when a sampled hyperparameter enters the
    # importance weights. A `Float64` buffer would throw inside ForwardDiff.
    nfreq = size(model.query_log_frequencies, 1)
    nnode = length(model.amplitude)
    out = Matrix{eltype(mean_intensity)}(undef, nfreq, nnode)
    for node in 1:nnode
        scale = model.amplitude[node]
        for bin in 1:nfreq
            out[bin, node] = scale * _interpolate(
                model.query_log_frequencies[bin, node],
                model.log_reference_frequencies,
                mean_intensity
            )
        end
    end
    return out
end

"""Mean spectral density `S_h(f)` in strain² Hz⁻¹."""
function spectral_density(model::CatalogModel, Λ::NamedTuple)
    shared = _shared(model, Λ)
    nodes = _node_intensity(model, _mean_intensity(model, shared.log_weights))
    return INCLINATION_MEAN .* (nodes * shared.kernel)
end

function _interpolation_matrix(query::AbstractVector{<:Real}, reference::AbstractVector{<:Real})
    matrix = zeros(length(query), length(reference))
    for (row, value) in enumerate(query)
        value > reference[end] && continue
        index = clamp(searchsortedlast(reference, value), 1, length(reference) - 1)
        fraction = clamp(
            (value - reference[index]) / (reference[index + 1] - reference[index]), 0.0, 1.0)
        matrix[row, index] = 1 - fraction
        matrix[row, index + 1] = fraction
    end
    return matrix
end

"""Intensity second moment on the observed grid, per unit time."""
function intensity_second_moment(model::CatalogModel, Λ::NamedTuple)
    shared = _shared(model, Λ)
    weights = exp.(shared.log_weights) ./ length(shared.log_weights)
    gram = (model.intensity .* weights') * transpose(model.intensity)
    nfreq = size(model.query_log_frequencies, 1)
    moment = zeros(eltype(gram), nfreq, nfreq)
    gw_distance = shared.ratio .*
                  [luminosity_distance(shared.cosmology, z) for z in model.redshift]
    distance_factor = @. (model.reference_distance / gw_distance)^2
    variance_kernel = shared.kernel .* distance_factor
    for node in eachindex(model.amplitude)
        interpolation = _interpolation_matrix(
            view(model.query_log_frequencies, :, node), model.log_reference_frequencies)
        scaled = (model.amplitude[node]^2) .*
                 (interpolation * gram * transpose(interpolation))
        moment .+= variance_kernel[node] .* scaled
    end
    return INCLINATION_RAW_SECOND_MOMENT .* moment
end

"""Observer-frame merger rate in events per second."""
function total_merger_rate(model::CatalogModel, Λ::NamedTuple)
    return _shared(model, Λ).total_rate
end

"""Importance-weight effective sample size as a fraction of the catalog."""
function importance_relative_ess(model::CatalogModel, Λ::NamedTuple)
    return relative_ess(_log_weights(model, Λ))
end

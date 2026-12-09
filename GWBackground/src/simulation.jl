# Event projection and Gaussian cross-power draws.
# `project_background` is deterministic. `simulate_background` draws with an
# `AbstractRNG`; with detector noise off, the pair spectra sit on `γ_ab S_h`.

const _PAIR_RESPONSE_DENOMINATOR = 5.0
const BACKGROUND_FORMAT_VERSION = 2

"""One realized background on a detector network."""
struct BackgroundDraw
    frequencies::Vector{Float64}
    pair_spectral_density::Matrix{Float64}
    segment_counts::Vector{Int}
end

function _event_sky(source::NamedTuple)
    return (
        get(source, :right_ascension, 0.0),
        get(source, :declination, 0.0),
        get(source, :polarization_angle, 0.0)
    )
end

"""
    project_background(sources, frequencies, generator, detectors; observation_seconds)

Incoherent pair spectra of the supplied events, in Hz⁻¹, divided by
`observation_seconds`. No random numbers are drawn. `segment_counts` is one
entry, the number of events.
"""
function project_background(
        sources,
        frequencies::AbstractRange{Float64},
        generator::AbstractWaveformGenerator,
        detectors;
        observation_seconds::Real
)
    observation_seconds > 0 || throw(ArgumentError("observation_seconds must be positive"))
    network = Network(detectors)
    pair_list = pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("project_background needs at least one detector pair"))
    by_name = Dict(detector.name => detector for detector in network.detectors)
    geometries = Dict(name => detector_geometry(detector) for (name, detector) in by_name)
    nfreq = length(frequencies)
    power = zeros(length(pair_list), nfreq)
    for source in sources
        polarizations = hphc_fd(frequencies, waveform_parameters(source, generator), generator)
        plus = polarizations[:, 1]
        cross = polarizations[:, 2]
        right_ascension, declination, polarization_angle = _event_sky(source)
        strain = Dict{String, Vector{ComplexF64}}()
        for (name, geometry) in geometries
            plus_factor,
            cross_factor = antenna_pattern(
                response_tensor(geometry), 0.0;
                right_ascension, declination, polarization_angle
            )
            delay = time_delay_from_geocenter(
                detector_location(geometry), 0.0; right_ascension, declination)
            strain[name] = @. (plus_factor * plus + cross_factor * cross) *
                              cis(-2π * frequencies * delay)
        end
        for (index, (first, second)) in enumerate(pair_list)
            power[index, :] .+= real.(conj.(strain[first]) .* strain[second])
        end
    end
    spectrum = _PAIR_RESPONSE_DENOMINATOR .* power ./ observation_seconds
    return BackgroundDraw(collect(frequencies), spectrum, [length(sources)])
end

"""
    simulate_background(rng, strain_spectral_density, detectors, frequencies;
        observation_time, num_segments=1, expected_count=1, simulate_detector_noise=false)

Pair cross powers whose noise-free value is `γ_ab(f) S_h(f)`. `observation_time`
is in years, the same boundary as [`pair_cross_power_std`](@ref). Segment counts
are Poisson with mean `expected_count`. Detector noise, when requested, is
independent normal with that pair's standard deviation. The stream is not
required to match any other implementation.
"""
function simulate_background(
        rng::AbstractRNG,
        strain_spectral_density::AbstractVector{<:Real},
        detectors,
        frequencies::AbstractVector{<:Real};
        observation_time::Real,
        num_segments::Integer = 1,
        expected_count::Real = 1.0,
        simulate_detector_noise::Bool = false
)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    num_segments > 0 || throw(ArgumentError("num_segments must be positive"))
    expected_count >= 0 || throw(ArgumentError("expected_count must be nonnegative"))
    length(strain_spectral_density) == length(frequencies) ||
        throw(DimensionMismatch("strain spectral density must match the frequency grid"))
    network = Network(detectors)
    pair_list = pairs(network)
    by_name = Dict(detector.name => detector for detector in network.detectors)
    counts = [rand(rng, Poisson(expected_count)) for _ in 1:num_segments]
    spectrum = Matrix{Float64}(undef, length(pair_list), length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = by_name[first]
        detector_2 = by_name[second]
        overlap = overlap_reduction_function(frequencies, detector_1, detector_2)
        mean = overlap .* strain_spectral_density
        if simulate_detector_noise
            sigma = pair_cross_power_std(
                detector_1.psd(frequencies), detector_2.psd(frequencies), frequencies;
                observation_time
            )
            spectrum[index, :] = mean .+ sigma .* randn(rng, length(frequencies))
        else
            spectrum[index, :] = mean
        end
    end
    return BackgroundDraw(Float64.(collect(frequencies)), spectrum, counts)
end

"""
    write_background(path, draw::BackgroundDraw)

HDF5 format version 2 with datasets `frequencies`, `segment_counts`, and
`pair_spectral_density`.
"""
function write_background(path::AbstractString, draw::BackgroundDraw)
    h5open(path, "w") do file
        attrs(file)["format_version"] = BACKGROUND_FORMAT_VERSION
        file["frequencies"] = draw.frequencies
        file["segment_counts"] = draw.segment_counts
        file["pair_spectral_density"] = draw.pair_spectral_density
    end
    return path
end

"""Read a format-version-2 background written by [`write_background`](@ref)."""
function read_background(path::AbstractString)
    return h5open(path, "r") do file
        version = attrs(file)["format_version"]
        version == BACKGROUND_FORMAT_VERSION || throw(ArgumentError(
            "background format_version $(version) is not $(BACKGROUND_FORMAT_VERSION)"))
        BackgroundDraw(
            Float64.(read(file, "frequencies")),
            Float64.(read(file, "pair_spectral_density")),
            Int.(read(file, "segment_counts"))
        )
    end
end

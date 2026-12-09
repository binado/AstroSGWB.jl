# Event projection and Gaussian cross-power draws.
# `project_background` is deterministic. `simulate_background` draws with an
# `AbstractRNG`; with detector noise off, the pair spectra sit on `γ_ab S_h`.

# Multiplicative factor taking the per-pair projected power to `γ_ab S_h`: the 2 from the
# unpolarized +/× split (`S_h = 2/T Σ|h|²`) times the 5/2 ORF normalization
# (`γ = 5/2 ΣFF`). It multiplies the spectrum; it is not a divisor.
const _PAIR_RESPONSE_SCALE = 2 * NORMALIZED_ORF_SCALE
const BACKGROUND_FORMAT_VERSION = 2

"""One realized background on a detector network."""
struct BackgroundDraw
    frequencies::Vector{Float64}
    pair_spectral_density::Matrix{Float64}
    segment_counts::Vector{Int}
    function BackgroundDraw(
            frequencies::Vector{Float64},
            pair_spectral_density::Matrix{Float64},
            segment_counts::Vector{Int}
        )
        size(pair_spectral_density, 2) == length(frequencies) ||
            throw(DimensionMismatch("pair_spectral_density columns must match frequencies"))
        return new(frequencies, pair_spectral_density, segment_counts)
    end
end

function _event_sky(source::NamedTuple)
    for key in (:right_ascension, :declination, :polarization_angle)
        haskey(source, key) || throw(
            ArgumentError(
                "source is missing the `$key` column; sky position and polarization angle " *
                    "are required (a default would silently collapse the sky distribution)"
            )
        )
    end
    return (source.right_ascension, source.declination, source.polarization_angle)
end

"""
    project_background(sources, generator, detectors, frequencies; observation_time)

Incoherent pair spectra of the supplied events, in Hz⁻¹, divided by
`observation_time` (in years). No random numbers are drawn. `segment_counts` is
one entry, the number of events.
"""
function project_background(
        sources,
        generator::AbstractWaveformGenerator,
        detectors,
        frequencies::AbstractRange{<:Real};
        observation_time::Real
    )
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    duration = year_to_second(observation_time)
    network = Network(detectors)
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("project_background needs at least one detector pair"))
    det_vec = network.detectors
    name_to_idx = Dict(detector.name => i for (i, detector) in enumerate(det_vec))
    geometries = [detector_geometry(detector) for detector in det_vec]
    tensors = [response_tensor(geometry) for geometry in geometries]
    locations = [detector_location(geometry) for geometry in geometries]
    pair_indices = [(name_to_idx[a], name_to_idx[b]) for (a, b) in pair_list]

    freq_range = range(
        Float64(first(frequencies));
        step = Float64(step(frequencies)),
        length = length(frequencies)
    )
    freq_vec = collect(freq_range)
    nfreq = length(freq_range)
    ndet = length(det_vec)
    npair = length(pair_indices)

    strain = Matrix{ComplexF64}(undef, nfreq, ndet)
    power_t = zeros(Float64, nfreq, npair)
    for source in sources
        polarizations = hphc_fd(freq_range, waveform_parameters(source, generator), generator)
        plus = @view polarizations[:, 1]
        cross = @view polarizations[:, 2]
        right_ascension, declination, polarization_angle = _event_sky(source)
        for d in 1:ndet
            plus_factor,
                cross_factor = antenna_pattern(
                tensors[d], 0.0;
                right_ascension, declination, polarization_angle
            )
            delay = time_delay_from_geocenter(
                locations[d], 0.0; right_ascension, declination
            )
            @inbounds for f in 1:nfreq
                strain[f, d] = (plus_factor * plus[f] + cross_factor * cross[f]) *
                    cis(-2π * freq_vec[f] * delay)
            end
        end
        for (p, (ia, ib)) in enumerate(pair_indices)
            @inbounds for f in 1:nfreq
                power_t[f, p] += real(conj(strain[f, ia]) * strain[f, ib])
            end
        end
    end
    spectrum = _PAIR_RESPONSE_SCALE .* Matrix(transpose(power_t)) ./ duration
    return BackgroundDraw(freq_vec, spectrum, [length(sources)])
end

"""
    simulate_background([rng], strain_spectral_density, detectors, frequencies;
        observation_time, num_segments=1, expected_count=1, simulate_detector_noise=false)

Pair cross powers whose noise-free value is `γ_ab(f) S_h(f)`. `observation_time`
is in years, the same boundary as [`pair_cross_power_std`](@ref). `segment_counts`
is Poisson-drawn metadata (`num_segments` segments with mean `expected_count`)
recorded for the HDF5 background format and does not scale `pair_spectral_density`.
Detector noise, when requested, is independent normal with that pair's standard
deviation.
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
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("simulate_background needs at least two detectors"))
    by_name = Dict(detector.name => detector for detector in network.detectors)
    counts = [rand(rng, Poisson(expected_count)) for _ in 1:num_segments]
    spectrum = Matrix{Float64}(undef, length(pair_list), length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = by_name[first]
        detector_2 = by_name[second]
        overlap = overlap_reduction_function(detector_1, detector_2, frequencies)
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

function simulate_background(
        strain_spectral_density::AbstractVector{<:Real},
        detectors,
        frequencies::AbstractVector{<:Real};
        kwargs...
    )
    return simulate_background(
        Random.default_rng(), strain_spectral_density, detectors, frequencies; kwargs...
    )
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
        haskey(attrs(file), "format_version") ||
            throw(ArgumentError("$path is missing the format_version attribute"))
        version = attrs(file)["format_version"]
        version == BACKGROUND_FORMAT_VERSION || throw(
            ArgumentError(
                "background format_version $(version) is not $(BACKGROUND_FORMAT_VERSION)"
            )
        )
        for key in ("frequencies", "pair_spectral_density", "segment_counts")
            haskey(file, key) ||
                throw(ArgumentError("$path is missing dataset $(repr(key))"))
        end
        BackgroundDraw(
            Float64.(read(file, "frequencies")),
            Float64.(read(file, "pair_spectral_density")),
            Int.(read(file, "segment_counts"))
        )
    end
end

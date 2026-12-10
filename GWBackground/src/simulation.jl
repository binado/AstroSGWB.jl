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

function _projection_pairs(network::Network)
    pairs = detector_pairs(network)
    isempty(pairs) && throw(ArgumentError("background projection needs at least two detectors"))
    index = Dict(name => i for (i, name) in enumerate(network.names))
    return [(index[a], index[b]) for (a, b) in pairs]
end

function _project_event!(strain, source, generator, network, frequencies)
    polarizations = hphc_fd(frequencies, waveform_parameters(source, generator), generator)
    right_ascension, declination, polarization_angle = _event_sky(source)
    for (d, detector) in enumerate(network.detectors)
        plus, cross = antenna_pattern(
            right_ascension, declination, polarization_angle, 0.0, detector
        )
        delay = time_delay_from_geocenter(right_ascension, declination, 0.0, detector)
        @inbounds for f in eachindex(frequencies)
            strain[f, d] = (plus * polarizations[f, 1] + cross * polarizations[f, 2]) *
                cis(-2π * frequencies[f] * delay)
        end
    end
    return strain
end

function _add_pair_power!(power, strain, pairs)
    for (p, (a, b)) in enumerate(pairs)
        @inbounds for f in axes(strain, 1)
            power[f, p] += real(conj(strain[f, a]) * strain[f, b])
        end
    end
    return power
end

function _projection_frequencies(frequencies::AbstractRange{<:Real})
    return range(Float64(first(frequencies)); step = Float64(step(frequencies)), length = length(frequencies))
end

"""
    project_background(sources, generator, network, frequencies; observation_time)

Incoherent pair spectra of the supplied event rows, in Hz⁻¹, divided by
`observation_time` (in years). No random numbers are drawn. `segment_counts` is
one entry, the number of events.
"""
function project_background(
        sources,
        generator::AbstractWaveformGenerator,
        network::Network,
        frequencies::AbstractRange{<:Real};
        observation_time::Real
    )
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    duration = year_to_second(observation_time)
    pairs = _projection_pairs(network)
    grid = _projection_frequencies(frequencies)
    strain = Matrix{ComplexF64}(undef, length(grid), length(network))
    power = zeros(Float64, length(grid), length(pairs))
    for source in sources
        _project_event!(strain, source, generator, network, grid)
        _add_pair_power!(power, strain, pairs)
    end
    spectrum = _PAIR_RESPONSE_SCALE .* permutedims(power) ./ duration
    return BackgroundDraw(collect(grid), spectrum, [length(sources)])
end

function _detector_noise_amplitudes(network, frequencies, segment_duration, outside)
    return [
        sqrt(segment_duration * psd(f, curve; outside) / 4)
            for f in frequencies, curve in network.psds
    ]
end

function _add_detector_noise!(strain, rng, amplitudes)
    for i in eachindex(strain, amplitudes)
        strain[i] += amplitudes[i] * complex(randn(rng), randn(rng))
    end
    return strain
end

"""
    simulate_background([rng], sources, generator, network, frequencies;
        observer_rate_hz, num_segments, segment_duration, simulate_detector_noise=false,
        outside=:error)

Simulate a background from an event pool of named columns. Each segment gets a
Poisson count with mean `observer_rate_hz * segment_duration`. The rate is in
mergers per second and must describe the same population and redshift window
as the pool. Draws select distinct rows across all segments. Event arrival times
are uniform relative to the segment center and detector geometry is fixed at
GMST zero. Each waveform is projected entirely into its assigned segment.

The returned pair spectra blend the incoherent event power with the coherent
segment power, including detector noise when enabled. The weight on the
coherent term is `1 / sqrt(segment_duration * Δf)`. Each bin must hold a
positive whole number of segment Fourier modes. `segment_duration` is in
seconds and rows follow [`detector_pairs`](@ref) order.

`outside` is passed to `psd` for detector noise at frequencies a PSD table does
not cover. `:error` throws and `:zero` leaves that detector noiseless there.
"""
function simulate_background(
        rng::AbstractRNG,
        sources::NamedTuple,
        generator::AbstractWaveformGenerator,
        network::Network,
        frequencies::AbstractRange{<:Real};
        observer_rate_hz::Real,
        num_segments::Integer,
        segment_duration::Real,
        simulate_detector_noise::Bool = false,
        outside::Symbol = :error
    )
    outside in (:error, :zero) || throw(ArgumentError("outside must be :error or :zero"))
    isfinite(observer_rate_hz) && observer_rate_hz >= 0 ||
        throw(ArgumentError("observer_rate_hz must be finite and nonnegative"))
    num_segments > 0 || throw(ArgumentError("num_segments must be positive"))
    isfinite(segment_duration) && segment_duration > 0 ||
        throw(ArgumentError("segment_duration must be finite and positive"))
    grid = _projection_frequencies(frequencies)
    modes = segment_duration * frequency_bin_width(grid)
    modes >= 1 - 1.0e-8 && isapprox(modes, round(modes); atol = 1.0e-8, rtol = 0) ||
        throw(ArgumentError("each bin must contain a positive whole number of segment Fourier modes"))

    pairs = _projection_pairs(network)
    columns = values(sources)
    pool_size = isempty(columns) ? 0 : length(first(columns))
    all(column -> length(column) == pool_size, columns) ||
        throw(DimensionMismatch("all event pool columns must have the same length"))

    counts = rand(rng, Poisson(observer_rate_hz * segment_duration), num_segments)
    required = sum(counts)
    required <= pool_size ||
        throw(ArgumentError("the event pool has $pool_size rows, but the draw requires $required"))
    rows = required == 0 ? Int[] : randperm(rng, pool_size)

    # A separate stream keeps counts, row selection and arrival times identical
    # when detector noise is toggled.
    noise_rng = Xoshiro(rand(rng, UInt64))
    amplitudes = simulate_detector_noise ?
        _detector_noise_amplitudes(network, grid, segment_duration, outside) : nothing
    event_strain = Matrix{ComplexF64}(undef, length(grid), length(network))
    segment_strain = similar(event_strain)
    incoherent = zeros(Float64, length(grid), length(pairs))
    coherent = zero(incoherent)
    next_row = 1
    for count in counts
        fill!(segment_strain, 0)
        for _ in 1:count
            row = rows[next_row]
            next_row += 1
            source = map(column -> column[row], sources)
            arrival_time = (rand(rng) - 0.5) * segment_duration
            _project_event!(event_strain, source, generator, network, grid)
            _add_pair_power!(incoherent, event_strain, pairs)
            @inbounds for f in eachindex(grid)
                phase = cis(-2π * grid[f] * arrival_time)
                for d in axes(event_strain, 2)
                    segment_strain[f, d] += phase * event_strain[f, d]
                end
            end
        end
        if amplitudes !== nothing
            _add_detector_noise!(segment_strain, noise_rng, amplitudes)
        end
        _add_pair_power!(coherent, segment_strain, pairs)
    end
    ratio = inv(sqrt(round(modes)))
    duration = num_segments * segment_duration
    power = @. (1 - ratio) * incoherent + ratio * coherent
    spectrum = _PAIR_RESPONSE_SCALE .* permutedims(power) ./ duration
    return BackgroundDraw(collect(grid), spectrum, counts)
end

function simulate_background(
        sources::NamedTuple,
        generator::AbstractWaveformGenerator,
        network::Network,
        frequencies::AbstractRange{<:Real};
        kwargs...
    )
    return simulate_background(Random.default_rng(), sources, generator, network, frequencies; kwargs...)
end

"""
    simulate_background([rng], strain_spectral_density, network, frequencies;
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
        network::Network,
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
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("simulate_background needs at least two detectors"))
    counts = [rand(rng, Poisson(expected_count)) for _ in 1:num_segments]
    spectrum = Matrix{Float64}(undef, length(pair_list), length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = network[first]
        detector_2 = network[second]
        overlap = overlap_reduction_function(
            detector_1.detector, detector_2.detector, frequencies
        )
        mean = overlap .* strain_spectral_density
        if simulate_detector_noise
            sigma = pair_cross_power_std(
                psd.(frequencies, detector_1.psd; outside = :inf), psd.(frequencies, detector_2.psd; outside = :inf),
                frequencies;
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
        network::Network,
        frequencies::AbstractVector{<:Real};
        kwargs...
    )
    return simulate_background(
        Random.default_rng(), strain_spectral_density, network, frequencies; kwargs...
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

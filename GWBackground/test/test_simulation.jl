using FrequencyDomainWaveforms: TaylorF2
using GWBackground:
    BackgroundDraw,
    Network,
    overlap_reduction_function,
    project_background,
    read_background,
    second_to_year,
    simulate_background,
    write_background
using Random: Xoshiro
using Test

const _FREQUENCIES = range(30.0; step = 10.0, length = 4)

function _event()
    return (;
        mass_1 = 36.0,
        mass_2 = 29.0,
        luminosity_distance = 400.0,
        right_ascension = 0.4,
        declination = -0.2,
        polarization_angle = 0.3,
        a_1 = 0.0,
        a_2 = 0.0,
        tilt_1 = 0.0,
        tilt_2 = 0.0,
    )
end

@testset "project_background is deterministic" begin
    detectors = Network([:H1, :L1])
    events = (_event(),)
    first = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    second = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    half = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(500.0)
    )
    empty = project_background(
        (), TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0)
    )
    @test first.pair_spectral_density == second.pair_spectral_density
    @test first.segment_counts == [1]
    @test half.pair_spectral_density ≈ 2 .* first.pair_spectral_density
    @test all(isfinite, first.pair_spectral_density)
    @test empty.pair_spectral_density == zeros(1, length(_FREQUENCIES))
    @test empty.segment_counts == [0]
end

@testset "noise-free simulation sits on the overlap times the spectrum" begin
    detectors = Network([:H1, :L1, :V1])
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    quiet = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    other = simulate_background(
        Xoshiro(2), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false
    )
    @test quiet.pair_spectral_density == other.pair_spectral_density
    for (index, (first, second)) in enumerate(((:H1, :L1), (:H1, :V1), (:L1, :V1)))
        overlap = overlap_reduction_function(
            detectors[first].detector, detectors[second].detector, frequencies
        )
        @test quiet.pair_spectral_density[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = simulate_background(
        spectrum, detectors, frequencies; observation_time = 1.0
    )
    @test default_rng_draw.pair_spectral_density ≈ quiet.pair_spectral_density
    noisy = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    again = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true
    )
    @test noisy.pair_spectral_density == again.pair_spectral_density
    @test noisy.pair_spectral_density != quiet.pair_spectral_density
end

@testset "background HDF5 round trip" begin
    draw = BackgroundDraw([10.0, 20.0], [1.0 2.0; 3.0 4.0], [2, 0, 5])
    path = tempname() * ".h5"
    write_background(path, draw)
    recovered = read_background(path)
    @test recovered.frequencies == draw.frequencies
    @test recovered.pair_spectral_density == draw.pair_spectral_density
    @test recovered.segment_counts == draw.segment_counts
    rm(path)
end

@testset "missing source columns are errors, not defaults" begin
    using GWBackground: waveform_parameters
    source = (mass_1 = 30.0, mass_2 = 25.0, luminosity_distance = 500.0)
    generator = TaylorF2()
    @test waveform_parameters(source, generator).theta_jn == 0.0
    @test waveform_parameters(merge(source, (inclination = 0.7,)), generator).theta_jn ==
        0.7
    @test_throws ArgumentError waveform_parameters(
        merge(source, (spin_1z = 0.1,)), generator
    )
    @test_throws ArgumentError GWBackground._event_sky(source)
end

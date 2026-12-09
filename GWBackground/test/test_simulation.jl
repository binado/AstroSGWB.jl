using FrequencyDomainWaveforms: TaylorF2
using HDF5: create_group, h5open
using GWBackground:
                    BackgroundDraw,
                    Detector,
                    overlap_reduction_function,
                    project_background,
                    read_background,
                    read_population_file,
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
        tilt_2 = 0.0
    )
end

@testset "project_background is deterministic" begin
    detectors = [Detector("H1"), Detector("L1")]
    events = (_event(),)
    first = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0))
    second = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0))
    half = project_background(
        events, TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(500.0))
    empty = project_background(
        (), TaylorF2(), detectors, _FREQUENCIES; observation_time = second_to_year(1000.0))
    @test first.pair_spectral_density == second.pair_spectral_density
    @test first.segment_counts == [1]
    @test half.pair_spectral_density ≈ 2 .* first.pair_spectral_density
    @test all(isfinite, first.pair_spectral_density)
    @test empty.pair_spectral_density == zeros(1, length(_FREQUENCIES))
    @test empty.segment_counts == [0]
end

@testset "noise-free simulation sits on the overlap times the spectrum" begin
    detectors = [Detector("H1"), Detector("L1"), Detector("V1")]
    frequencies = range(25.0; step = 25.0, length = 3)
    spectrum = [1.0e-48, 4.0e-49, 1.0e-49]
    quiet = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false)
    other = simulate_background(
        Xoshiro(2), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = false)
    @test quiet.pair_spectral_density == other.pair_spectral_density
    for (index, (first, second)) in enumerate((("H1", "L1"), ("H1", "V1"), ("L1", "V1")))
        overlap = overlap_reduction_function(
            Detector(first), Detector(second), frequencies)
        @test quiet.pair_spectral_density[index, :] ≈ overlap .* spectrum
    end
    default_rng_draw = simulate_background(
        spectrum, detectors, frequencies; observation_time = 1.0)
    @test default_rng_draw.pair_spectral_density ≈ quiet.pair_spectral_density
    noisy = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true)
    again = simulate_background(
        Xoshiro(1), spectrum, detectors, frequencies;
        observation_time = 1.0, simulate_detector_noise = true)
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

function _write_columns(path, columns)
    h5open(path, "w") do file
        group = create_group(file, "source_parameters")
        for (name, values) in columns
            group[name] = values
        end
    end
end

@testset "population catalogue round trip" begin
    columns = Dict(
        "distance" => [100.0, 250.0],
        "right_ascension" => [0.1, 1.2],
        "declination" => [-0.3, 0.4],
        "polarization_angle" => [0.0, 0.5],
        "source_frame_mass_1" => [30.0, 12.0],
        "source_frame_mass_2" => [20.0, 11.0]
    )
    csv_path = tempname() * ".csv"
    header = collect(keys(columns))
    open(csv_path, "w") do io
        println(io, join(header, ","))
        for row in 1:2
            println(io, join((columns[name][row] for name in header), ","))
        end
    end
    from_csv = read_population_file(csv_path)
    @test from_csv isa NamedTuple
    @test from_csv.luminosity_distance == columns["distance"]
    @test from_csv.source_frame_mass_1 == columns["source_frame_mass_1"]
    @test !haskey(from_csv, :distance)
    hdf5_path = tempname() * ".h5"
    _write_columns(hdf5_path, columns)
    from_hdf5 = read_population_file(hdf5_path)
    @test from_hdf5.luminosity_distance == columns["distance"]
    @test from_hdf5.declination == columns["declination"]
    @test_throws ArgumentError read_population_file(tempname() * ".txt")
    dup_csv = tempname() * ".csv"
    open(dup_csv, "w") do io
        println(io,
            "distance,distance,right_ascension,declination,polarization_angle,source_frame_mass_1,source_frame_mass_2")
        println(io, "100,200,0.1,0.2,0.3,1.4,1.2")
    end
    @test_throws ArgumentError read_population_file(dup_csv)
    rm(csv_path)
    rm(hdf5_path)
    rm(dup_csv)
end

@testset "missing source columns are errors, not defaults" begin
    using GWBackground: waveform_parameters
    source = (mass_1 = 30.0, mass_2 = 25.0, luminosity_distance = 500.0)
    generator = TaylorF2()
    @test waveform_parameters(source, generator).theta_jn == 0.0
    @test waveform_parameters(merge(source, (inclination = 0.7,)), generator).theta_jn ==
          0.7
    @test_throws ArgumentError waveform_parameters(
        merge(source, (spin_1z = 0.1,)), generator)
    @test_throws ArgumentError GWBackground._event_sky(source)
end

@testset "population catalogue rejects incomplete files" begin
    header(columns) = join(columns, ",")
    full = ["distance", "right_ascension", "declination", "polarization_angle",
        "source_frame_mass_1", "source_frame_mass_2"]
    function write_csv(columns)
        path = tempname() * ".csv"
        open(path, "w") do io
            println(io, header(columns))
            println(io, join(fill("1.0", length(columns)), ","))
        end
        return path
    end
    # A missing sky or distance column names itself.
    for dropped in ("distance", "right_ascension", "declination", "polarization_angle")
        path = write_csv(filter(!=(dropped), full))
        @test_throws ArgumentError read_population_file(path)
        rm(path)
    end
    # Only one mass of the pair is not a mass pair.
    path = write_csv(filter(!=("source_frame_mass_2"), full))
    @test_throws ArgumentError read_population_file(path)
    rm(path)
    # Unsorted columns come back sorted and with `distance` renamed.
    path = write_csv(reverse(full))
    catalogue = read_population_file(path)
    @test collect(keys(catalogue)) == sort(collect(keys(catalogue)))
    @test haskey(catalogue, :luminosity_distance) && !haskey(catalogue, :distance)
    rm(path)
end

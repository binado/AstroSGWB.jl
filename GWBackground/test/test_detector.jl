using GWBackground
using GWBackground:
                    Detector,
                    DetectorGeometry,
                    Network,
                    PowerSpectralDensity,
                    antenna_pattern,
                    detector_geometry,
                    detector_location,
                    effective_psd,
                    gaussian_bin_scale,
                    frequency_bin_width,
                    default_detector_data_dir,
                    isotropic_overlap_reduction_function,
                    load_detector,
                    network_cross_power_std,
                    overlap_reduction_function,
                    pair_cross_power_std,
                    pairs,
                    pairwise_overlap_reduction_function,
                    response_tensor,
                    select_network,
                    time_delay_from_geocenter
using NPZ
using Test

# Reference arrays from GWFast: `test/fixtures/orf_gwfast_reference.npz`.
# Regenerate from the repo root with::
#   uv run --script scripts/generate_orf_fixtures.py
# (Same logic as Python `asgwb/scripts/generate_orf_fixtures.py`, pinned gwfast.)

@testset "ORF matches Python asgwb GWFast reference fixture" begin
    path = joinpath(@__DIR__, "fixtures", "orf_gwfast_reference.npz")
    if !isfile(path)
        # Fixture is not committed; copy from Python `asgwb` (see comment above).
        @test_skip false
    else
        data = NPZ.npzread(path)
        freqs = Vector{Float64}(vec(data["frequencies"]))
        pairs = (("H1", "L1", "H1_L1"), ("H1", "V1", "H1_V1"), ("L1", "V1", "L1_V1"))
        for (n1, n2, key) in pairs
            ref = Vector{Float64}(vec(data[key]))
            d1 = Detector(n1)
            d2 = Detector(n2)
            jl = overlap_reduction_function(freqs, d1, d2)
            @test size(jl) == size(ref)
            @test jl≈ref atol=1.0e-4 rtol=1.0e-6
        end
        dets = [Detector("H1"), Detector("L1"), Detector("V1")]
        pw = pairwise_overlap_reduction_function(freqs, dets)
        @test pw[1, 2, :]≈Vector{Float64}(vec(data["H1_L1"])) atol=1.0e-4 rtol=1.0e-6
        @test pw[1, 3, :]≈Vector{Float64}(vec(data["H1_V1"])) atol=1.0e-4 rtol=1.0e-6
        @test pw[2, 3, :]≈Vector{Float64}(vec(data["L1_V1"])) atol=1.0e-4 rtol=1.0e-6
    end
end

@testset "PowerSpectralDensity file load" begin
    noise = joinpath(default_detector_data_dir(), "noise_curves", "AplusDesign_psd.txt")
    psd_obj = PowerSpectralDensity(noise; curve_type = :psd)
    x_min = first(psd_obj.frequency)
    x_max = last(psd_obj.frequency)
    ε = 1.0e-6 * (x_max - x_min)
    v = psd_obj([20.0, 100.0, 1e6])
    @test isfinite(v[1]) && isfinite(v[2])
    @test v[3] == Inf
    @test psd_obj(x_min) == psd_obj.psd[1]
    @test psd_obj(x_max) == psd_obj.psd[end]
    @test psd_obj(x_min - ε) == Inf
    @test psd_obj(x_max + ε) == Inf
end

@testset "Detector from vendored TOML" begin
    d = Detector("H1")
    @test d.name == "H1"
    @test d.length == 4.0
    @test_throws ArgumentError Detector("NONEXISTENT_DETECTOR_XYZ")
    v = Detector("V1")
    @test v.name == "V1"
    @test v.length == 3.0
end

@testset "effective_psd and gaussian_bin_scale" begin
    d1 = Detector("H1")
    d2 = Detector("L1")
    f = collect(range(20.0; step = 20.0, length = 16))
    eff = effective_psd(f, [d1, d2])
    @test length(eff) == length(f)
    @test all(isfinite, eff) && all(eff .> 0)
    scale = gaussian_bin_scale(;
        effective_psd = eff,
        frequencies = f,
        observation_time_sec = 3.15576e7
    )
    @test length(scale) == length(f)
    @test all(isfinite, scale) && all(scale .> 0)
end

@testset "parity observation reconstructs effective_psd from detectors" begin
    if !@isdefined parity_catalog
        include(joinpath(@__DIR__, "parity_test_cache.jl"))
    end
    d1 = Detector("H1")
    d2 = Detector("L1")
    obs = parity_problem_context(:posterior_v2_minimal, [d1, d2])
    @test length(obs.effective_psd) == length(obs.frequencies)
    # Every bin handed to the likelihood is scored; the DC bin (f=0 Hz, possibly Inf
    # PSD) is sliced off by the caller, so all bins here are finite.
    @test all(isfinite, obs.effective_psd)
end

@testset "response tensors include elevation and tilt" begin
    flat = DetectorGeometry(0.4, -2.0, 0.0, 0.3, 0.3 + π / 2, 0.0, 0.0)
    tilted = DetectorGeometry(0.4, -2.0, 0.0, 0.3, 0.3 + π / 2, 0.2, -0.1)
    raised = DetectorGeometry(0.4, -2.0, 150.0, 0.3, 0.3 + π / 2, 0.0, 0.0)
    @test response_tensor(tilted) ≉ response_tensor(flat)
    @test detector_location(raised)[3] > detector_location(flat)[3]
    plus, cross = antenna_pattern(
        response_tensor(flat), 0.1;
        right_ascension = 1.2, declination = -0.4, polarization_angle = 0.3
    )
    @test isfinite(plus) && isfinite(cross)
    delay = time_delay_from_geocenter(
        detector_location(flat), 0.0;
        right_ascension = 1.2, declination = -0.4
    )
    @test abs(delay) < 0.05
end

@testset "co-located L-shaped detectors have unit overlap" begin
    here = DetectorGeometry(0.6, 1.1, 20.0, 0.2, 0.2 + π / 2, 0.0, 0.0)
    γ = isotropic_overlap_reduction_function([0.0, 30.0], here, here)
    @test γ ≈ [1.0, 1.0] atol = 2.0e-3
end

@testset "network pairs and cross-power scales" begin
    network = Network([load_detector("V1"), load_detector("H1"), load_detector("L1")])
    @test pairs(network) == [("H1", "L1"), ("H1", "V1"), ("L1", "V1")]
    @test_throws ArgumentError select_network(("H1", "K1"), network.detectors)
    @test_throws ArgumentError Network([Detector("H1"), Detector("H1")])
    f = [20.0, 40.0, 60.0]
    h1, l1 = Detector("H1"), Detector("L1")
    γ = overlap_reduction_function(f, h1, l1)
    σ_pair = pair_cross_power_std(h1.psd(f), l1.psd(f), f; observation_time = 1.0)
    σ_network = network_cross_power_std(effective_psd(f, [h1, l1]), f; observation_time = 1.0)
    @test σ_network ≈ σ_pair ./ abs.(γ) rtol = 1.0e-10
    @test network_cross_power_std(effective_psd(f, [h1, l1]), f; observation_time = 1.0) ≈
          gaussian_bin_scale(;
        effective_psd = effective_psd(f, [h1, l1]),
        frequencies = f,
        observation_time_sec = SECONDS_PER_YEAR
    )
end

@testset "parity observation is deterministic for the same paths and detectors" begin
    if !@isdefined parity_catalog
        include(joinpath(@__DIR__, "parity_test_cache.jl"))
    end
    dets = [Detector("H1"), Detector("L1")]
    obs1 = parity_problem_context(:posterior, dets)
    obs2 = parity_problem_context(:posterior, dets)
    @test obs1.effective_psd == obs2.effective_psd
end

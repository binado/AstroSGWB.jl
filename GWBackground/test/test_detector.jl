using FastGaussQuadrature: gausslegendre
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
                    detector_pairs,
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

# atol is 3e-3, not tighter: GWFast places vertices on its own Earth model, while ours uses
# WGS-84 with elevation and arm tilt. A wrong azimuth convention is off by ~0.5 at 20 Hz.
@testset "ORF matches Python asgwb GWFast reference fixture" begin
    path = joinpath(@__DIR__, "fixtures", "orf_gwfast_reference.npz")
    if !isfile(path)
        # Fixture missing: regenerate it (see comment above).
        @test_skip false
    else
        data = NPZ.npzread(path)
        freqs = Vector{Float64}(vec(data["frequencies"]))
        pairs = (("H1", "L1", "H1_L1"), ("H1", "V1", "H1_V1"), ("L1", "V1", "L1_V1"))
        for (n1, n2, key) in pairs
            ref = Vector{Float64}(vec(data[key]))
            d1 = Detector(n1)
            d2 = Detector(n2)
            jl = overlap_reduction_function(d1, d2, freqs)
            @test size(jl) == size(ref)
            @test maximum(abs, jl .- ref) < 3.0e-3
        end
        dets = [Detector("H1"), Detector("L1"), Detector("V1")]
        pw = pairwise_overlap_reduction_function(dets, freqs)
        @test maximum(abs, pw[1, 2, :] .- Vector{Float64}(vec(data["H1_L1"]))) < 3.0e-3
        @test maximum(abs, pw[1, 3, :] .- Vector{Float64}(vec(data["H1_V1"]))) < 3.0e-3
        @test maximum(abs, pw[2, 3, :] .- Vector{Float64}(vec(data["L1_V1"]))) < 3.0e-3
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
    eff = effective_psd([d1, d2], f)
    @test length(eff) == length(f)
    @test all(isfinite, eff) && all(eff .> 0)
    scale = gaussian_bin_scale(;
        effective_psd = eff,
        frequencies = f,
        observation_time = 1.0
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
    @test_throws DimensionMismatch antenna_pattern(
        zeros(2, 2), 0.0;
        right_ascension = 0.0, declination = 0.0, polarization_angle = 0.0
    )
end

@testset "co-located L-shaped detectors have unit overlap" begin
    here = DetectorGeometry(0.6, 1.1, 20.0, 0.2, 0.2 + π / 2, 0.0, 0.0)
    γ = isotropic_overlap_reduction_function(here, here, [0.0, 30.0])
    @test γ ≈ [1.0, 1.0] atol = 1.0e-12
end

@testset "overlap coefficients stay accurate across the series/direct crossover" begin
    for α in (0.0, 1.0e-4, 0.01001, 0.02, 0.1, 0.29, 0.31, 1.0)
        got = GWBackground._overlap_coefficients(α)
        exact = α == 0 ?
                (5 - 10 / 3 + 5 / 15, -10 + 40 / 3 - 50 / 15, 2.5 - 25 / 3 + 87.5 / 15) :
                GWBackground._overlap_coefficients(big(α))
        @test collect(got) ≈ collect(Float64.(exact)) atol = 1.0e-10
    end
    @test_throws ArgumentError SkySample([0.0, 1.0], [0.0, 0.0], [-0.5, 1.5])
end

function _gauss_sky(n_mu, n_phi)
    cosine, cosine_weight = gausslegendre(n_mu)
    n = n_mu * n_phi
    right_ascension = Vector{Float64}(undef, n)
    declination = Vector{Float64}(undef, n)
    weight = Vector{Float64}(undef, n)
    dφ = 2π / n_phi
    k = 1
    for i in 1:n_mu
        declination_i = asin(clamp(cosine[i], -1, 1))
        for j in 1:n_phi
            right_ascension[k] = (j - 0.5) * dφ
            declination[k] = declination_i
            weight[k] = cosine_weight[i] * dφ / (4π)
            k += 1
        end
    end
    return SkySample(right_ascension, declination, weight)
end

@testset "closed-form overlap matches a resolved sky integral" begin
    h1 = detector_geometry(Detector("H1"))
    l1 = detector_geometry(Detector("L1"))
    v1 = detector_geometry(Detector("V1"))
    frequencies = [0.0, 25.0, 100.0, 200.0, 500.0]
    sky = _gauss_sky(64, 128)
    for (first, second) in ((h1, l1), (h1, v1), (l1, v1))
        analytic = isotropic_overlap_reduction_function(first, second, frequencies)
        numeric = isotropic_overlap_reduction_function(first, second, frequencies, sky)
        @test analytic ≈ numeric atol = 1.0e-10
        d1 = response_tensor(first)
        d2 = response_tensor(second)
        @test analytic[1] ≈ 2 * sum(d1 .* d2) atol = 1.0e-12
    end
    flat = DetectorGeometry(0.7, -2.0, 0.0, 0.4, 0.4 + π / 2, 0.0, 0.0)
    tilted = DetectorGeometry(0.7, -2.0, 0.0, 0.4, 0.4 + π / 2, 0.25, -0.15)
    raised = DetectorGeometry(0.7, -2.0, 2.0e3, 0.4, 0.4 + π / 2, 0.0, 0.0)
    partner = detector_geometry(Detector("V1"))
    reference = isotropic_overlap_reduction_function(flat, partner, [100.0])
    @test isotropic_overlap_reduction_function(tilted, partner, [100.0]) ≉ reference
    @test isotropic_overlap_reduction_function(raised, partner, [100.0]) ≉ reference
end

@testset "network pairs and cross-power scales" begin
    network = Network([load_detector("V1"), load_detector("H1"), load_detector("L1")])
    @test detector_pairs(network) == [("H1", "L1"), ("H1", "V1"), ("L1", "V1")]
    @test_throws ArgumentError select_network(("H1", "K1"), network.detectors)
    @test_throws ArgumentError Network([Detector("H1"), Detector("H1")])
    f = [20.0, 40.0, 60.0]
    h1, l1 = Detector("H1"), Detector("L1")
    γ = overlap_reduction_function(h1, l1, f)
    σ_pair = pair_cross_power_std(h1.psd(f), l1.psd(f), f; observation_time = 1.0)
    σ_network = network_cross_power_std(effective_psd([h1, l1], f), f; observation_time = 1.0)
    @test σ_network ≈ σ_pair ./ abs.(γ) rtol = 1.0e-10
    @test network_cross_power_std(effective_psd([h1, l1], f), f; observation_time = 1.0) ≈
          gaussian_bin_scale(;
        effective_psd = effective_psd([h1, l1], f),
        frequencies = f,
        observation_time = 1.0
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

using ForwardDiff
using GWBackground:
                    CatalogModel,
                    DenseGaussianLikelihood,
                    Detector,
                    DiagonalGaussianLikelihood,
                    FlatLCDM,
                    ReferenceCatalog,
                    SkySample,
                    amplitude_estimate,
                    amplitude_variance,
                    amplitude_weights,
                    covariance,
                    cross_correlation_estimator,
                    generalized_overlap_reduction_function,
                    log_likelihood,
                    luminosity_distance,
                    mean_cross_power,
                    spectral_density
using LinearAlgebra: Diagonal, diag, dot
using Test

function _likelihood_model()
    cosmology = FlatLCDM(67.66, 0.3)
    frequencies = [10.0, 30.0, 60.0, 120.0]
    intensity = hcat(fill(1.0e-46, 4), fill(2.0e-46, 4))
    catalog = ReferenceCatalog(;
        frequencies,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(cosmology, 0.05)
    )
    return CatalogModel(
        catalog;
        frequencies = [30.0, 60.0],
        num_redshift_nodes = 6,
        merger_rate = (redshift, Λ) -> fill(Λ.R₀, length(redshift)),
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        target_matches_proposal = true
    )
end

const _DETECTORS = [Detector("H1"), Detector("L1"), Detector("V1")]
const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

function _sky(shift)
    return SkySample(
        [0.2 + shift, 1.4, 2.6, 4.0],
        [0.3, -0.4, 0.8, -0.2],
        fill(0.25, 4)
    )
end

@testset "generalized overlaps follow the sky sample" begin
    frequencies = [30.0, 60.0]
    sky = _sky(0.0)
    first = generalized_overlap_reduction_function(frequencies, _DETECTORS, sky)
    second = generalized_overlap_reduction_function(frequencies, _DETECTORS, sky)
    other = generalized_overlap_reduction_function(frequencies, _DETECTORS, _sky(0.7))
    @test first == second
    @test first != other
end

@testset "three-detector Gaussian likelihoods" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    spectrum = spectral_density(model, _Λ)
    signal = let
        provisional = DiagonalGaussianLikelihood(
            model, _DETECTORS, frequencies, zeros(3, 2); observation_time = 1.0)
        mean_cross_power(provisional, _Λ)
    end
    diagonal = DiagonalGaussianLikelihood(
        model, _DETECTORS, frequencies, signal; observation_time = 1.0)
    dense = DenseGaussianLikelihood(
        model, _DETECTORS, frequencies, signal, _sky(0.0); observation_time = 1.0)
    @test mean_cross_power(diagonal, _Λ) ≈ signal
    @test mean_cross_power(dense, _Λ) ≈ signal
    diagonal_covariance = covariance(diagonal, _Λ)
    @test diagonal_covariance isa Diagonal
    @test diagonal_covariance ≈ Diagonal(diag(diagonal_covariance))
    # The stored data are the mean, so the quadratic term vanishes.
    variance = diag(diagonal_covariance)
    expected = -0.5 * (sum(log, variance) + length(variance) * log(2π))
    @test log_likelihood(diagonal, _Λ) ≈ expected
    dense_covariance = covariance(dense, _Λ)
    @test dense_covariance ≉ diagonal_covariance
    @test !iszero(dense_covariance - Diagonal(diag(dense_covariance)))
    @test log_likelihood(diagonal, _Λ) > log_likelihood(diagonal, merge(_Λ, (; R₀ = 90.0)))
    @test isfinite(log_likelihood(dense, _Λ))
    weights = amplitude_weights(diagonal, _Λ)
    flat = [signal[pair, bin] for pair in 1:3 for bin in 1:2]
    @test amplitude_estimate(weights, flat) ≈ 1
    @test amplitude_variance(weights, diagonal_covariance) ≈
          1 / sum(flat .^ 2 ./ diag(diagonal_covariance))

    @test_throws ArgumentError amplitude_weights(dense, _Λ)
    @test cross_correlation_estimator(signal, frequencies, _DETECTORS) ≈ spectrum rtol = 1.0e-8
end

@testset "diagonal likelihood gradients follow the importance weights" begin
    frequencies = [10.0, 30.0, 60.0, 120.0]
    intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4))
    catalog = ReferenceCatalog(;
        frequencies,
        intensity,
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05)
    )
    function log_prob(intrinsic, Λ)
        return [-0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 2.0)^2 for i in 1:2]
    end
    model = CatalogModel(
        catalog;
        frequencies = [30.0, 60.0],
        num_redshift_nodes = 6,
        merger_rate = (redshift, Λ) -> fill(Λ.R₀, length(redshift)),
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        log_prob,
        target_matches_proposal = false
    )
    band = [30.0, 60.0]
    observed = zeros(3, 2)
    likelihood = DiagonalGaussianLikelihood(
        model, _DETECTORS, band, observed; observation_time = 1.0)
    score(μ) = log_likelihood(likelihood, merge(_Λ, (; μ)))
    μ0 = 32.0
    gradient = ForwardDiff.derivative(score, μ0)
    step = 1.0e-4
    finite = (score(μ0 + step) - score(μ0 - step)) / (2 * step)
    @test isfinite(gradient)
    @test gradient ≈ finite rtol = 1.0e-4
end

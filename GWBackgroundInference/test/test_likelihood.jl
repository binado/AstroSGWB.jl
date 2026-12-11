using ForwardDiff
using BackgroundCosmology: FlatLCDM, luminosity_distance
using GWBackground:
    CatalogModel,
    InspiralBackground,
    NORMALIZED_ORF_SCALE,
    Network,
    ReferenceCatalog,
    Reweighting,
    SkySample,
    cross_correlation_estimator,
    spectral_density,
    stokes_overlap_reduction_functions
using GWDistributions: year_to_second
using Distributions: MvNormal, logpdf
using GWBackgroundInference:
    AbstractGaussianLikelihood,
    DenseGaussianLikelihood,
    DiagonalGaussianLikelihood,
    amplitude_estimate,
    amplitude_variance,
    amplitude_weights,
    covariance,
    covariance_components,
    forward,
    log_likelihood,
    mean_cross_power
using LinearAlgebra: Diagonal, Symmetric, diag, dot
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
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0
    )
end

const _DETECTORS = Network([:H1, :L1, :V1])
const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

function _sky(shift)
    return SkySample(
        [0.2 + shift, 1.4, 2.6, 4.0],
        [0.3, -0.4, 0.8, -0.2],
        fill(0.25, 4)
    )
end

@testset "dense covariance includes count, intensity and polarization" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    observed = zeros(3, 2)
    observation_time = 0.4
    sky = _sky(0.0)
    diagonal = DiagonalGaussianLikelihood(model, _DETECTORS, frequencies, observed; observation_time)
    dense = DenseGaussianLikelihood(model, _DETECTORS, frequencies, observed, sky; observation_time)
    pass = forward(dense, _Λ)
    components = covariance_components(dense, pass)
    @test keys(components) == (:detector, :count, :intensity, :linear, :circular)
    @test components == covariance_components(dense, _Λ)
    @test components.detector == covariance(diagonal, _Λ)
    @test sum(components) ≈ covariance(dense, _Λ) rtol = 1.0e-13

    seconds = year_to_second(observation_time)
    mean = vec(permutedims(mean_cross_power(dense, _Λ)))
    expected_count = pass.derived.total_merger_rate * seconds
    @test components.count ≈ mean * transpose(mean) / expected_count rtol = 1.0e-13

    overlaps = stokes_overlap_reduction_functions(_DETECTORS, frequencies, sky)
    indices = [(pair, bin) for pair in 1:3 for bin in 1:2]
    term(overlap) = [
        NORMALIZED_ORF_SCALE^2 / seconds * overlap[pair, bin, other, other_bin] *
            pass.intensity_second_moment[bin, other_bin] for
            (pair, bin) in indices, (other, other_bin) in indices
    ]
    @test components.count + components.intensity ≈ term(overlaps.II) rtol = 1.0e-13
    @test components.linear ≈ term((overlaps.QQ + overlaps.UU) / 71) rtol = 1.0e-13
    @test components.circular ≈ term((69 / 71) * overlaps.VV) rtol = 1.0e-13

    no_mergers = covariance_components(dense, merge(_Λ, (; R₀ = 0.0)))
    @test sum(no_mergers) == no_mergers.detector
    @test all(iszero, (no_mergers.count, no_mergers.intensity, no_mergers.linear, no_mergers.circular))
end

@testset "three-detector Gaussian likelihoods" begin
    model = _likelihood_model()
    frequencies = [30.0, 60.0]
    spectrum = spectral_density(model, _Λ)
    signal = let
        provisional = DiagonalGaussianLikelihood(
            model, _DETECTORS, frequencies, zeros(3, 2); observation_time = 1.0
        )
        mean_cross_power(provisional, _Λ)
    end
    diagonal = DiagonalGaussianLikelihood(
        model, _DETECTORS, frequencies, signal; observation_time = 1.0
    )
    dense = DenseGaussianLikelihood(
        model, _DETECTORS, frequencies, signal, _sky(0.0); observation_time = 1.0
    )
    @test diagonal isa AbstractGaussianLikelihood
    @test dense isa AbstractGaussianLikelihood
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
    @test cross_correlation_estimator(signal, _DETECTORS, frequencies) ≈ spectrum rtol = 1.0e-8

    # Dense likelihood must be differentiable w.r.t. cosmology and rate parameters.
    dR0 = ForwardDiff.derivative(r -> log_likelihood(dense, merge(_Λ, (; R₀ = r))), 40.0)
    @test isfinite(dR0) && !iszero(dR0)
    dH0 = ForwardDiff.derivative(h -> log_likelihood(dense, merge(_Λ, (; H0 = h))), 70.0)
    @test isfinite(dH0) && !iszero(dH0)

    # InspiralBackground plugs directly into DiagonalGaussianLikelihood.
    inspiral = InspiralBackground(
        (z, Λ) -> Λ.R₀;
        frequencies,
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    inspiral_lik = DiagonalGaussianLikelihood(
        inspiral, _DETECTORS, frequencies, signal; observation_time = 1.0
    )
    @test isfinite(log_likelihood(inspiral_lik, _Λ))
    # A dense likelihood needs an intensity second moment, which only a CatalogModel has.
    @test_throws MethodError DenseGaussianLikelihood(
        inspiral, _DETECTORS, frequencies, signal, _sky(0.0); observation_time = 1.0
    )
    # A forward pass scores identically to a direct evaluation, and carries the catalog's
    # derived quantities only when the model has them.
    @test log_likelihood(diagonal, forward(diagonal, _Λ)) ≈ log_likelihood(diagonal, _Λ)
    @test log_likelihood(dense, forward(dense, _Λ)) ≈ log_likelihood(dense, _Λ)
    @test forward(diagonal, _Λ).intensity_second_moment === nothing
    @test keys(forward(dense, _Λ).derived) == (:total_merger_rate, :importance_relative_ess)
    @test forward(inspiral_lik, _Λ).derived == (;)

    @test_throws ArgumentError DiagonalGaussianLikelihood(
        model, Network([:H1]), frequencies, zeros(0, 2); observation_time = 1.0
    )
end

@testset "dense log likelihood is the Gaussian density of its mean and covariance" begin
    model = _likelihood_model()
    # Detector and shot noise both scale as 1/T, so only the rate can make shot noise dominate.
    Λ = merge(_Λ, (; R₀ = 3.0e6))
    frequencies = [30.0, 60.0]
    diagonal = DiagonalGaussianLikelihood(
        model, _DETECTORS, frequencies, zeros(3, 2); observation_time = 1.0
    )
    observed = 1.3 .* mean_cross_power(diagonal, Λ)
    dense = DenseGaussianLikelihood(
        model, _DETECTORS, frequencies, observed, _sky(0.0); observation_time = 1.0
    )
    flatten(x) = vec(permutedims(x))
    reference(C) = logpdf(
        MvNormal(flatten(mean_cross_power(dense, Λ)), Symmetric(Matrix(C))), flatten(observed)
    )
    full = reference(covariance(dense, Λ))
    @test !isapprox(full, reference(covariance_components(dense, Λ).detector); rtol = 1.0e-3)
    @test log_likelihood(dense, Λ) ≈ full rtol = 1.0e-10
end

function _reweighted_model()
    catalog = ReferenceCatalog(;
        frequencies = [10.0, 30.0, 60.0, 120.0],
        intensity = hcat(fill(1.0e-46, 4), fill(4.0e-46, 4)),
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift = 0.05,
        reference_distance = luminosity_distance(FlatLCDM(67.66, 0.3), 0.05)
    )
    function log_prob(intrinsic, Λ)
        return [-0.5 * ((intrinsic.mass_1[i] - Λ.μ) / 2.0)^2 for i in 1:2]
    end
    return CatalogModel(
        catalog;
        frequencies = [30.0, 60.0],
        num_redshift_nodes = 6,
        merger_rate = (z, Λ) -> Λ.R₀,
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        weighting = Reweighting(log_prob)
    )
end

# The ForwardDiff derivative of the log likelihood in `μ` matches a central finite difference.
function _test_μ_gradient(likelihood)
    score(μ) = log_likelihood(likelihood, merge(_Λ, (; μ)))
    μ0 = 32.0
    gradient = ForwardDiff.derivative(score, μ0)
    step = 1.0e-4
    finite = (score(μ0 + step) - score(μ0 - step)) / (2 * step)
    @test isfinite(gradient)
    return @test gradient ≈ finite rtol = 1.0e-4
end

@testset "diagonal likelihood gradients follow the importance weights" begin
    likelihood = DiagonalGaussianLikelihood(
        _reweighted_model(), _DETECTORS, [30.0, 60.0], zeros(3, 2); observation_time = 1.0
    )
    _test_μ_gradient(likelihood)
end

@testset "dense likelihood gradients follow the importance weights" begin
    model = _reweighted_model()
    band = [30.0, 60.0]
    provisional = DenseGaussianLikelihood(
        model, _DETECTORS, band, zeros(3, 2), _sky(0.0); observation_time = 1.0
    )
    observed = 0.8 .* mean_cross_power(provisional, merge(_Λ, (; μ = 30.0)))
    likelihood = DenseGaussianLikelihood(
        model, _DETECTORS, band, observed, _sky(0.0); observation_time = 1.0
    )
    _test_μ_gradient(likelihood)
end

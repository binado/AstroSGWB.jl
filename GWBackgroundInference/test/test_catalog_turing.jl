using Distributions: Uniform, logpdf
using GWBackground:
                    CatalogModel,
                    DenseGaussianLikelihood,
                    Detector,
                    DiagonalGaussianLikelihood,
                    FlatLCDM,
                    ReferenceCatalog,
                    SkySample,
                    log_likelihood,
                    luminosity_distance,
                    mean_cross_power,
                    spectral_density
using GWBackgroundInference: gwbackground_diagonal_marginal_turing_model,
                             gwbackground_turing_model
using Test
using Turing

@model function _shape_prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    return (; H0, Ωm)
end

@model function _full_prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H0, Ωm, R₀)
end

const _BAND = range(30.0; step = 30.0, length = 3)

function _catalog()
    cosmology = FlatLCDM(67.66, 0.3)
    frequencies = range(20.0; step = 20.0, length = 6)
    intensity = fill(1.0e-43, length(frequencies), 2)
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
        frequencies = _BAND,
        num_redshift_nodes = 6,
        merger_rate = (redshift, Λ) -> fill(Λ.R₀, length(redshift)),
        minimum_redshift = 0.05,
        maximum_redshift = 1.0,
        target_matches_proposal = true
    )
end

function _independent_log_integral(log_values, nodes)
    shift = maximum(log_values)
    total = 0.0
    for index in 1:(length(nodes) - 1)
        width = nodes[index + 1] - nodes[index]
        total += 0.5 * width *
                 (exp(log_values[index] - shift) + exp(log_values[index + 1] - shift))
    end
    return shift + log(total)
end

const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

@testset "catalog likelihood Turing model" begin
    catalog = _catalog()
    spectrum = spectral_density(catalog, _Λ)
    @test spectral_density(catalog, merge(_Λ, (; R₀ = 2 * _Λ.R₀))) ≈ 2 .* spectrum
    @test spectral_density(catalog, merge(_Λ, (; H0 = 2 * _Λ.H0))) ≈ spectrum ./ 2
    detectors = [Detector("H1"), Detector("L1")]
    frequencies = _BAND
    signal = let
        provisional = DiagonalGaussianLikelihood(
            catalog, detectors, frequencies, zeros(1, length(frequencies));
            observation_time = 1.0)
        mean_cross_power(provisional, _Λ)
    end
    likelihood = DiagonalGaussianLikelihood(
        catalog, detectors, frequencies, signal; observation_time = 1.0)
    general = gwbackground_turing_model(likelihood, _full_prior())
    prior_density = logpdf(Uniform(40.0, 100.0), _Λ.H0) +
                    logpdf(Uniform(0.1, 0.5), _Λ.Ωm) +
                    logpdf(Uniform(10.0, 80.0), _Λ.R₀)
    @test Turing.logjoint(general, _Λ) ≈
          prior_density + log_likelihood(likelihood, _Λ)
    @test isfinite(Turing.logjoint(general | (; R₀ = _Λ.R₀), (; H0 = _Λ.H0, Ωm = _Λ.Ωm)))
    shape = (; H0 = _Λ.H0, Ωm = _Λ.Ωm)
    nodes = collect(range(10.0, 80.0; length = 401))
    log_joints = [Turing.logjoint(general, merge(shape, (; R₀ = value))) for value in nodes]
    marginal = gwbackground_diagonal_marginal_turing_model(
        likelihood, _shape_prior(), (; R₀ = _Λ.R₀), Uniform(10.0, 80.0),
        collect(range(10.0, 80.0; length = 129)))
    @test Turing.logjoint(marginal, shape) ≈
          _independent_log_integral(log_joints, nodes) atol = 1.0e-3
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    dense = DenseGaussianLikelihood(
        catalog, detectors, frequencies, signal, sky; observation_time = 1.0)
    @test_throws ArgumentError gwbackground_turing_model(dense, _shape_prior())
end

using Distributions: Uniform, logpdf
using GWBackground:
                    CatalogModel,
                    DenseGaussianLikelihood,
                    Detector,
                    DiagonalGaussianLikelihood,
                    FlatLCDM,
                    InspiralBackground,
                    ReferenceCatalog,
                    SkySample,
                    importance_relative_ess,
                    log_likelihood,
                    luminosity_distance,
                    mean_cross_power,
                    spectral_density,
                    total_merger_rate
using GWBackgroundInference: gwbackground_turing_model
using Test
using Turing
using Turing: DynamicPPL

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
        maximum_redshift = 1.0
    )
end

const _Λ = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0)

const _DETECTORS = [Detector("H1"), Detector("L1")]

function _diagonal_setup()
    catalog = _catalog()
    signal = let
        provisional = DiagonalGaussianLikelihood(
            catalog, _DETECTORS, _BAND, zeros(1, length(_BAND)); observation_time = 1.0)
        mean_cross_power(provisional, _Λ)
    end
    likelihood = DiagonalGaussianLikelihood(
        catalog, _DETECTORS, _BAND, signal; observation_time = 1.0)
    return catalog, signal, likelihood
end

const _PRIOR_DENSITY = logpdf(Uniform(40.0, 100.0), _Λ.H0) +
                       logpdf(Uniform(0.1, 0.5), _Λ.Ωm) +
                       logpdf(Uniform(10.0, 80.0), _Λ.R₀)

@testset "catalog spectrum scales in R₀ and 1/H0" begin
    catalog = _catalog()
    spectrum = spectral_density(catalog, _Λ)
    @test spectral_density(catalog, merge(_Λ, (; R₀ = 2 * _Λ.R₀))) ≈ 2 .* spectrum
    @test spectral_density(catalog, merge(_Λ, (; H0 = 2 * _Λ.H0))) ≈ spectrum ./ 2
end

@testset "diagonal catalog logjoint is prior plus likelihood" begin
    catalog, _, likelihood = _diagonal_setup()
    general = gwbackground_turing_model(likelihood, _full_prior())
    @test Turing.logjoint(general, _Λ) ≈ _PRIOR_DENSITY + log_likelihood(likelihood, _Λ)
    @test isfinite(Turing.logjoint(general | (; R₀ = _Λ.R₀), (; H0 = _Λ.H0, Ωm = _Λ.Ωm)))
    recorded = DynamicPPL.ParamsWithStats(DynamicPPL.InitFromParams(_Λ), general).params
    @test recorded[@varname(total_merger_rate)] ≈ total_merger_rate(catalog, _Λ)
    @test recorded[@varname(importance_relative_ess)] ≈ importance_relative_ess(catalog, _Λ)
end

@testset "dense catalog likelihood scores and samples" begin
    catalog, signal, _ = _diagonal_setup()
    sky = SkySample([0.2, 1.4, 2.6, 4.0], [0.3, -0.4, 0.8, -0.2], fill(0.25, 4))
    dense = DenseGaussianLikelihood(
        catalog, _DETECTORS, _BAND, signal, sky; observation_time = 1.0)
    @test Turing.logjoint(gwbackground_turing_model(dense, _full_prior()), _Λ) ≈
          _PRIOR_DENSITY + log_likelihood(dense, _Λ)
    dense_turing = gwbackground_turing_model(dense, _full_prior()) | (; R₀ = _Λ.R₀)
    chain = sample(
        dense_turing, Turing.NUTS(2, 0.8), 2;
        progress = false, initial_params = InitFromParams((; H0 = _Λ.H0, Ωm = _Λ.Ωm)))
    @test size(chain, 1) == 2
end

@testset "InspiralBackground also works in gwbackground_turing_model" begin
    _, signal, _ = _diagonal_setup()
    inspiral = InspiralBackground(
        (redshift, Λ) -> fill(Λ.R₀, length(redshift));
        frequencies = _BAND,
        minimum_redshift = 0.0,
        maximum_redshift = 1.0,
        minimum_component_mass = 10.0,
        maximum_component_mass = 30.0,
        redshift_quadrature_order = 8
    )
    inspiral_lik = DiagonalGaussianLikelihood(
        inspiral, _DETECTORS, _BAND, signal; observation_time = 1.0)
    @test Turing.logjoint(gwbackground_turing_model(inspiral_lik, _full_prior()), _Λ) ≈
          _PRIOR_DENSITY + log_likelihood(inspiral_lik, _Λ)
end

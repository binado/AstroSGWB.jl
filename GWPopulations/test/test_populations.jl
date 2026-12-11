using Test
using ForwardDiff
using GWPopulations
using Distributions:
    ContinuousMultivariateDistribution,
    cdf, insupport, logpdf, MvLogNormal, MvNormal, MvNormalCanon, Normal,
    product_distribution, quantile, Uniform
using LinearAlgebra: I
import QuasiMonteCarlo
using Random
using Statistics: cov, mean, var

@testset "ordered mass, spin, tide, and cosine laws" begin
    uniform = OrderedUniformSourceMassPair(; low = 1.1, high = 2.5)
    @test logpdf(uniform, (2.0, 1.5)) ≈ log(2) - 2 * log(1.4)
    @test logpdf(uniform, (1.5, 2.0)) == -Inf
    @test logpdf(uniform, (3.0, 1.2)) == -Inf
    drawn = rand(MersenneTwister(1), uniform)
    @test insupport(uniform, (drawn[1], drawn[2]))

    gaussian = OrderedGaussianMassPair(; mass_mean = 1.4, mass_sigma = 0.1)
    component = Normal(1.4, 0.1)
    @test logpdf(gaussian, (1.5, 1.3)) ≈
        log(2) + logpdf(component, 1.5) + logpdf(component, 1.3)
    @test logpdf(gaussian, (1.3, 1.5)) == -Inf

    spin = UniformAlignedSpin()
    @test minimum(spin) == -0.05
    @test maximum(spin) == 0.05
    @test logpdf(spin, 0.0) ≈ -log(0.1)
    @test logpdf(spin, 0.2) == -Inf

    tide = UniformTidal()
    @test logpdf(tide, 1000.0) ≈ -log(2000)
    @test logpdf(tide, -1.0) == -Inf

    cosine = UniformCosine()
    @test logpdf(cosine, π / 2) ≈ -log(2)
    @test cdf(cosine, π / 2) ≈ 0.5
    @test quantile(cosine, 0.5) ≈ π / 2
    @test cdf(cosine, -1.0) == 0.0
    @test cdf(cosine, 4.0) == 1.0
end

SOBOL(seed) = QuasiMonteCarlo.SobolSample(;
    R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(seed))
)

const COBA_COLUMNS = (
    :source_frame_mass_1, :source_frame_mass_2, :spin_1z, :spin_2z,
    :lambda_1, :lambda_2, :inclination,
)

@testset "population construction" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    @test pop isa Population
    @test keys(pop.dists) ==
        (:source_frame_mass, :spin_1z, :spin_2z, :lambda_1, :lambda_2, :inclination)
    @test colnames(pop) == COBA_COLUMNS
    @test pop == product_distribution(pop.dists)

    sub = subpopulation(pop, (:inclination, :source_frame_mass))
    @test keys(sub.dists) == (:source_frame_mass, :inclination)
    @test_throws ArgumentError subpopulation(pop, ())
    @test_throws ArgumentError subpopulation(pop, (:source_frame_mass_1,))

    both = combine(pop, population(; extra = Uniform()))
    @test colnames(both) == (COBA_COLUMNS..., :extra)
    @test_throws ArgumentError combine(pop, population(; spin_1z = Uniform()))
    # A univariate entry may not shadow a column of a joint entry.
    clash = population(; m = MvNormal(zeros(2), I), m_1 = Uniform())
    @test_throws ArgumentError colnames(clash)
end

@testset "COBA i.i.d. draws and log density" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    samples = draw(MersenneTwister(2), pop, 8)
    @test keys(samples) == COBA_COLUMNS
    @test samples == draw(MersenneTwister(2), pop, 8)
    @test all(samples.source_frame_mass_1 .>= samples.source_frame_mass_2)
    @test all(abs.(samples.spin_1z) .<= 0.05)
    @test all(0 .<= samples.lambda_1 .<= 2000)
    @test all(isempty, draw(MersenneTwister(2), pop, 0))
    @test_throws ArgumentError draw(MersenneTwister(2), pop, -1)

    full = logdensity(pop, samples)
    masses = logdensity(subpopulation(pop, (:source_frame_mass,)), samples)
    @test all(isfinite, full)
    @test all(full .< masses)
    @test full ≈ [
        logpdf(pop.dists.source_frame_mass, [s.source_frame_mass_1, s.source_frame_mass_2]) +
            sum(logpdf(pop.dists[k], s[k]) for k in COBA_COLUMNS[3:end])
            for s in (map(c -> c[i], samples) for i in 1:8)
    ]
    outside = merge(samples, (source_frame_mass_2 = fill(10.0, 8),))
    @test all(logdensity(pop, outside) .== -Inf)

    # Differentiating w.r.t. mass hyperparameters must not fail on a Float64 buffer.
    dlow = ForwardDiff.derivative(1.0) do low
        sum(logdensity(coba(OrderedUniformSourceMassPair(; low, high = 2.5)), samples))
    end
    @test dlow ≈ 8 * (2 / (2.5 - 1.0))
end

@testset "log density validates its columns" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    samples = draw(MersenneTwister(3), pop, 6)
    @test_throws ArgumentError logdensity(pop, Base.structdiff(samples, (; spin_2z = nothing)))
    @test_throws ArgumentError logdensity(
        pop, Base.structdiff(samples, (; source_frame_mass_2 = nothing))
    )
    @test_throws DimensionMismatch logdensity(
        pop, merge(samples, (; spin_1z = samples.spin_1z[1:3]))
    )
    @test_throws DimensionMismatch logdensity(
        pop, merge(samples, (; source_frame_mass_2 = samples.source_frame_mass_2[1:3]))
    )
    # Columns outside the population may be absent or ragged.
    spin = subpopulation(pop, (:spin_1z,))
    only_spin = logdensity(spin, (; spin_1z = samples.spin_1z, other = [1.0]))
    @test length(only_spin) == 6 && all(isfinite, only_spin)
end

@testset "COBA quasi-Monte Carlo draws" begin
    pop = coba(OrderedUniformSourceMassPair(; low = 1.0, high = 2.5))
    n = 2^12
    draws = draw(SOBOL(42), pop, n)
    @test keys(draws) == COBA_COLUMNS
    @test all(col -> length(col) == n, draws)
    @test all(draws.source_frame_mass_1 .>= draws.source_frame_mass_2)
    @test all(1.0 .<= draws.source_frame_mass_2) && all(draws.source_frame_mass_1 .<= 2.5)
    @test all(abs.(draws.spin_1z) .<= 0.05) && all(abs.(draws.spin_2z) .<= 0.05)
    @test all(0.0 .<= draws.lambda_1 .<= 2000.0) && all(0.0 .<= draws.lambda_2 .<= 2000.0)
    @test all(0.0 .<= draws.inclination .<= π)
    @test all(isfinite, logdensity(pop, draws))

    # Exact moments for ordered uniform pair on [1.0, 2.5] and isotropic cosine inclination.
    @test mean(draws.source_frame_mass_1) ≈ 2.0 atol = 5.0e-3
    @test mean(draws.source_frame_mass_2) ≈ 1.5 atol = 5.0e-3
    @test var(draws.source_frame_mass_1) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test var(draws.source_frame_mass_2) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test mean(draws.spin_1z) ≈ 0.0 atol = 1.0e-3
    @test mean(draws.lambda_1) ≈ 1000.0 atol = 5.0
    @test mean(cos.(draws.inclination)) ≈ 0.0 atol = 5.0e-3
    @test mean(abs2, cos.(draws.inclination)) ≈ 1 / 3 atol = 5.0e-3

    @test draw(SOBOL(7), pop, 16) == draw(SOBOL(7), pop, 16)
    @test draw(SOBOL(7), pop, 16) != draw(SOBOL(8), pop, 16)

    # Ordered Gaussian mass pair moments: E[max/min] = μ ± σ/√π, Var = σ²(1 - 1/π).
    μ, σ = 1.4, 0.1
    gauss = coba(OrderedGaussianMassPair(; mass_mean = μ, mass_sigma = σ))
    gdraws = draw(SOBOL(99), gauss, n)
    @test all(gdraws.source_frame_mass_1 .>= gdraws.source_frame_mass_2)
    @test all(isfinite, logdensity(gauss, gdraws))
    @test mean(gdraws.source_frame_mass_1) ≈ μ + σ / sqrt(π) atol = 3.0e-3
    @test mean(gdraws.source_frame_mass_2) ≈ μ - σ / sqrt(π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_1) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_2) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3

    # Clamping keeps the Gaussian Rosenblatt transform finite at u = 0 or 1.
    edge = unit_transform(gauss.dists.source_frame_mass, [0.0 1.0; 0.0 1.0])
    @test all(isfinite, edge) && all(edge[1, :] .>= edge[2, :])

    # RandomSample takes any positive n.
    rdraws = draw(QuasiMonteCarlo.RandomSample(MersenneTwister(11)), pop, 10)
    @test keys(rdraws) == COBA_COLUMNS
    @test length(rdraws.source_frame_mass_1) == 10
    @test all(isfinite, logdensity(pop, rdraws))

    # A subpopulation keeps the full population's leading Sobol coordinates.
    full = draw(QuasiMonteCarlo.SobolSample(), pop, 16)
    sub = draw(
        QuasiMonteCarlo.SobolSample(),
        subpopulation(pop, (:spin_2z, :source_frame_mass, :spin_1z)), 16,
    )
    @test keys(sub) == (:source_frame_mass_1, :source_frame_mass_2, :spin_1z, :spin_2z)
    @test all(sub[k] == full[k] for k in keys(sub))

    @test_throws ArgumentError draw(QuasiMonteCarlo.SobolSample(), pop, 0)
    @test_throws ArgumentError draw(QuasiMonteCarlo.SobolSample(), pop, -4)
    @test_throws ArgumentError draw(QuasiMonteCarlo.SobolSample(), pop, 10)
    @test_throws ArgumentError draw(QuasiMonteCarlo.RandomSample(MersenneTwister(1)), pop, 0)
end

struct _SumPair <: ContinuousMultivariateDistribution end
Base.length(::_SumPair) = 2
GWPopulations.unit_transform(::_SumPair, U::AbstractMatrix{<:Real}) =
    [U[1, :]'; (U[1, :] .+ U[2, :])']

struct _UnsupportedJoint <: ContinuousMultivariateDistribution end
Base.length(::_UnsupportedJoint) = 2

struct _BadShapeJoint <: ContinuousMultivariateDistribution end
Base.length(::_BadShapeJoint) = 2
GWPopulations.unit_transform(::_BadShapeJoint, U::AbstractMatrix{<:Real}) = zeros(1, size(U, 2))

@testset "joint laws and the unit_transform hook" begin
    joint(d) = population(; xy = d, z = Uniform(0.0, 2.0))

    iso = joint(MvNormal(zeros(2), I))
    @test colnames(iso) == (:xy_1, :xy_2, :z)
    @test all(isfinite, logdensity(iso, draw(MersenneTwister(1), iso, 16)))
    iso_draws = draw(SOBOL(123), iso, 2^12)
    @test all(isfinite, logdensity(iso, iso_draws))
    @test cov(hcat(iso_draws.xy_1, iso_draws.xy_2)) ≈ [1.0 0.0; 0.0 1.0] atol = 3.0e-2
    @test mean(iso_draws.z) ≈ 1.0 atol = 5.0e-3

    μ = [1.5, -0.5]
    Σ = [2.0 0.9; 0.9 1.2]
    corr_draws = draw(SOBOL(321), joint(MvNormal(μ, Σ)), 2^12)
    @test [mean(corr_draws.xy_1), mean(corr_draws.xy_2)] ≈ μ atol = 2.0e-2
    @test cov(hcat(corr_draws.xy_1, corr_draws.xy_2)) ≈ Σ atol = 5.0e-2

    @test all(isfinite, unit_transform(MvNormal(μ, Σ), [0.0 1.0; 0.0 1.0]))
    @test all(isfinite, unit_transform(Normal(), [0.0 1.0]))

    canon = MvNormalCanon([1.0, -2.0], [2.0 0.5; 0.5 1.5])
    canon_draws = draw(SOBOL(456), joint(canon), 2^11)
    @test [mean(canon_draws.xy_1), mean(canon_draws.xy_2)] ≈ mean(canon) atol = 2.0e-2
    @test cov(hcat(canon_draws.xy_1, canon_draws.xy_2)) ≈ cov(canon) atol = 4.0e-2

    mln = MvLogNormal(MvNormal([0.0, 0.2], [0.1 0.02; 0.02 0.15]))
    mln_draws = draw(SOBOL(654), joint(mln), 2^11)
    @test all(>(0.0), mln_draws.xy_1) && all(>(0.0), mln_draws.xy_2)
    @test all(isfinite, logdensity(joint(mln), mln_draws))
    @test [mean(mln_draws.xy_1), mean(mln_draws.xy_2)] ≈ mean(mln) atol = 3.0e-2

    prod = product_distribution([Uniform(-1.0, 3.0), Normal(2.0, 0.5)])
    prod_draws = draw(SOBOL(789), joint(prod), 2^11)
    @test all(isfinite, logdensity(joint(prod), prod_draws))
    @test mean(prod_draws.xy_1) ≈ 1.0 atol = 1.0e-2
    @test mean(prod_draws.xy_2) ≈ 2.0 atol = 1.0e-2
    @test var(prod_draws.xy_2) ≈ 0.25 atol = 2.0e-2

    custom = draw(SOBOL(101), joint(_SumPair()), 2^10)
    @test all(custom.xy_1 .<= custom.xy_2 .<= custom.xy_1 .+ 1.0)
    @test mean(custom.xy_2) ≈ 1.0 atol = 5.0e-3

    @test_throws MethodError draw(QuasiMonteCarlo.SobolSample(), joint(_UnsupportedJoint()), 8)
    @test_throws DimensionMismatch draw(QuasiMonteCarlo.SobolSample(), joint(_BadShapeJoint()), 8)
end

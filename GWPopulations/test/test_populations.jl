using Test
using ForwardDiff
using GWPopulations
using Distributions:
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

@testset "COBA draws and site logpdf" begin
    Λ = (low = 1.0, high = 2.5)
    pop = COBA(OrderedUniformSourceMassPair, Λ)
    samples = rand(MersenneTwister(2), pop, 8)
    @test length(samples.source_frame_mass_1) == 8
    @test all(samples.source_frame_mass_1 .>= samples.source_frame_mass_2)
    @test all(abs.(samples.spin_1z) .<= 0.05)
    @test all(0 .<= samples.lambda_1 .<= 2000)
    full = logpdf(pop, samples)
    masses = logpdf(pop, samples; sites = (:source_frame_mass_1, :source_frame_mass_2))
    @test all(isfinite, full)
    @test all(full .< masses)
    outside = merge(samples, (source_frame_mass_2 = fill(10.0, 8),))
    @test all(logpdf(pop, outside) .== -Inf)

    # Differentiating w.r.t. mass hyperparameters must not fail on a Float64 buffer.
    dlow = ForwardDiff.derivative(1.0) do low
        sum(logpdf(COBA(OrderedUniformSourceMassPair, (; low, high = 2.5)), samples))
    end
    @test isfinite(dlow)
    @test dlow ≈ 8 * (2 / (2.5 - 1.0))
end

@testset "COBA logpdf validates its sample columns" begin
    pop = COBA(OrderedUniformSourceMassPair, (low = 1.0, high = 2.5))
    samples = rand(MersenneTwister(3), pop, 6)
    # A requested site that is absent is an error naming it.
    @test_throws ArgumentError logpdf(pop, Base.structdiff(samples, (; spin_2z = nothing)))
    # A requested mass site needs both mass columns.
    @test_throws ArgumentError logpdf(
        pop, Base.structdiff(samples, (; source_frame_mass_2 = nothing));
        sites = (:source_frame_mass_1,)
    )
    # Requested columns of different lengths are an error, not a silent truncation.
    @test_throws DimensionMismatch logpdf(
        pop, merge(samples, (; spin_1z = samples.spin_1z[1:3]))
    )
    # Unrequested columns may be absent or ragged.
    only_spin = logpdf(pop, (; spin_1z = samples.spin_1z); sites = (:spin_1z,))
    @test length(only_spin) == 6 && all(isfinite, only_spin)
    @test_throws ArgumentError logpdf(pop, samples; sites = ())
end

@testset "COBA QuasiMonteCarlo sampling" begin
    uniform_pop = COBA(OrderedUniformSourceMassPair, (low = 1.0, high = 2.5))
    sobol = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(42))
    )
    n = 2^12
    draws = QuasiMonteCarlo.sample(n, uniform_pop, sobol)
    @test keys(draws) == COBA_SITES
    @test all(col -> length(col) == n, draws)
    @test all(draws.source_frame_mass_1 .>= draws.source_frame_mass_2)
    @test all(1.0 .<= draws.source_frame_mass_2) && all(draws.source_frame_mass_1 .<= 2.5)
    @test all(abs.(draws.spin_1z) .<= 0.05) && all(abs.(draws.spin_2z) .<= 0.05)
    @test all(0.0 .<= draws.lambda_1 .<= 2000.0) && all(0.0 .<= draws.lambda_2 .<= 2000.0)
    @test all(0.0 .<= draws.inclination .<= π)
    @test all(isfinite, logpdf(uniform_pop, draws))

    # Exact moments for ordered uniform pair on [1.0, 2.5] and isotropic cosine inclination.
    @test mean(draws.source_frame_mass_1) ≈ 2.0 atol = 5.0e-3
    @test mean(draws.source_frame_mass_2) ≈ 1.5 atol = 5.0e-3
    @test var(draws.source_frame_mass_1) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test var(draws.source_frame_mass_2) ≈ (1.5^2) / 18 atol = 5.0e-3
    @test mean(draws.spin_1z) ≈ 0.0 atol = 1.0e-3
    @test mean(draws.lambda_1) ≈ 1000.0 atol = 5.0
    @test mean(cos.(draws.inclination)) ≈ 0.0 atol = 5.0e-3
    @test mean(abs2, cos.(draws.inclination)) ≈ 1 / 3 atol = 5.0e-3

    # Reproducibility with seeded OwenScramble.
    sobol_a = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(7))
    )
    sobol_b = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(7))
    )
    sobol_c = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(8))
    )
    @test QuasiMonteCarlo.sample(16, uniform_pop, sobol_a) ==
        QuasiMonteCarlo.sample(16, uniform_pop, sobol_b)
    @test QuasiMonteCarlo.sample(16, uniform_pop, sobol_a) !=
        QuasiMonteCarlo.sample(16, uniform_pop, sobol_c)

    # Ordered Gaussian mass pair moments: E[max/min] = μ ± σ/√π, Var = σ²(1 - 1/π).
    μ, σ = 1.4, 0.1
    gauss_pop = COBA(OrderedGaussianMassPair, (mass_mean = μ, mass_sigma = σ))
    gdraws = QuasiMonteCarlo.sample(
        n,
        gauss_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(99))
        )
    )
    @test all(gdraws.source_frame_mass_1 .>= gdraws.source_frame_mass_2)
    @test all(isfinite, logpdf(gauss_pop, gdraws))
    @test mean(gdraws.source_frame_mass_1) ≈ μ + σ / sqrt(π) atol = 3.0e-3
    @test mean(gdraws.source_frame_mass_2) ≈ μ - σ / sqrt(π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_1) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3
    @test var(gdraws.source_frame_mass_2) ≈ σ^2 * (1 - 1 / π) atol = 3.0e-3

    # Boundary clamping keeps Gaussian Rosenblatt transform finite even at u = 0 or 1.
    m1_edge, m2_edge = transform_component(
        OrderedGaussianMassPair(; mass_mean = μ, mass_sigma = σ),
        [0.0 1.0; 0.0 1.0]
    )
    @test all(isfinite, m1_edge) && all(isfinite, m2_edge)
    @test all(m1_edge .>= m2_edge)

    # RandomSample works for arbitrary positive n, including non-powers of two.
    rdraws = QuasiMonteCarlo.sample(
        10, uniform_pop, QuasiMonteCarlo.RandomSample(MersenneTwister(11))
    )
    @test keys(rdraws) == COBA_SITES
    @test length(rdraws.source_frame_mass_1) == 10
    @test all(rdraws.source_frame_mass_1 .>= rdraws.source_frame_mass_2)
    @test all(isfinite, logpdf(uniform_pop, rdraws))

    # Subset of sites returns canonical COBA_SITES order and preserves leading Sobol dims.
    full_unscrambled = QuasiMonteCarlo.sample(16, uniform_pop, QuasiMonteCarlo.SobolSample())
    subset_sites = (:spin_2z, :source_frame_mass_2, :spin_1z, :source_frame_mass_1)
    sub = QuasiMonteCarlo.sample(
        16, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = subset_sites
    )
    @test keys(sub) == (:source_frame_mass_1, :source_frame_mass_2, :spin_1z, :spin_2z)
    @test sub.source_frame_mass_1 == full_unscrambled.source_frame_mass_1
    @test sub.source_frame_mass_2 == full_unscrambled.source_frame_mass_2
    @test sub.spin_1z == full_unscrambled.spin_1z
    @test sub.spin_2z == full_unscrambled.spin_2z

    # Single 1D site works without requesting masses.
    one_site = QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = (:spin_1z,)
    )
    @test keys(one_site) == (:spin_1z,)
    @test length(one_site.spin_1z) == 8

    # Sample count and site validation invariants.
    @test_throws ArgumentError QuasiMonteCarlo.sample(0, uniform_pop, QuasiMonteCarlo.SobolSample())
    @test_throws ArgumentError QuasiMonteCarlo.sample(-4, uniform_pop, QuasiMonteCarlo.SobolSample())
    @test_throws ArgumentError QuasiMonteCarlo.sample(3, uniform_pop, QuasiMonteCarlo.SobolSample())
    @test_throws ArgumentError QuasiMonteCarlo.sample(10, uniform_pop, QuasiMonteCarlo.SobolSample())
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        0, uniform_pop, QuasiMonteCarlo.RandomSample(MersenneTwister(1))
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = ()
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = (:source_frame_mass_1,)
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = (:source_frame_mass_2,)
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = (:unknown_site,)
    )
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, uniform_pop, QuasiMonteCarlo.SobolSample(); sites = (:spin_1z, :spin_1z)
    )
end

struct _ToyPopulation <: AbstractPopulation
    mass::OrderedUniformSourceMassPair{Float64}
    chi::Uniform{Float64}
    inclination::UniformCosine
end

GWPopulations.population_components(pop::_ToyPopulation) = (
    (:m1, :m2) => pop.mass,
    :chi => pop.chi,
    :inclination => pop.inclination,
)

@testset "generic AbstractPopulation QMC, rand, and logpdf" begin
    @test COBA <: AbstractPopulation
    coba = COBA(OrderedUniformSourceMassPair, (low = 1.0, high = 2.5))
    @test population_sites(coba) == COBA_SITES

    toy = _ToyPopulation(
        OrderedUniformSourceMassPair(; low = 5.0, high = 15.0),
        Uniform(-0.5, 0.5),
        UniformCosine(),
    )
    @test population_sites(toy) == (:m1, :m2, :chi, :inclination)

    iid = rand(MersenneTwister(1), toy, 12)
    @test keys(iid) == (:m1, :m2, :chi, :inclination)
    @test all(iid.m1 .>= iid.m2)
    @test all(isfinite, logpdf(toy, iid))

    sobol = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(12))
    )
    draws = QuasiMonteCarlo.sample(2^11, toy, sobol)
    @test keys(draws) == (:m1, :m2, :chi, :inclination)
    @test all(draws.m1 .>= draws.m2)
    @test mean(draws.m1) ≈ 5.0 + 20.0 / 3 atol = 5.0e-2
    @test mean(draws.m2) ≈ 5.0 + 10.0 / 3 atol = 5.0e-2
    @test mean(draws.chi) ≈ 0.0 atol = 5.0e-3
    @test all(isfinite, logpdf(toy, draws))

    sub = QuasiMonteCarlo.sample(8, toy, QuasiMonteCarlo.SobolSample(); sites = (:chi,))
    @test keys(sub) == (:chi,)
    @test length(sub.chi) == 8
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, toy, QuasiMonteCarlo.SobolSample(); sites = (:m1,)
    )
end

struct _JointDistPopulation{D} <: AbstractPopulation
    joint::D
    z::Uniform{Float64}
end

GWPopulations.population_components(pop::_JointDistPopulation) = (
    (:x, :y) => pop.joint,
    :z => pop.z,
)

struct _CustomSumPair end

function GWPopulations.transform_component(::_CustomSumPair, u::AbstractMatrix{<:Real})
    size(u, 1) == 2 || throw(DimensionMismatch("expected 2 rows"))
    x = Float64.(@view(u[1, :]))
    y = Float64.(@. x + @view(u[2, :]))
    return (x, y)
end

struct _UnsupportedJoint end

struct _BadColumnCountJoint end
GWPopulations.transform_component(::_BadColumnCountJoint, u::AbstractMatrix{<:Real}) =
    (zeros(size(u, 2)),)

struct _BadColumnLengthJoint end
GWPopulations.transform_component(::_BadColumnLengthJoint, u::AbstractMatrix{<:Real}) =
    (zeros(size(u, 2) + 1), zeros(size(u, 2) + 1))

@testset "joint component transforms and extension interface" begin
    sobol = QuasiMonteCarlo.SobolSample(;
        R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(123))
    )

    # Isotropic MvNormal(zeros(2), I) works out of the box across rand, logpdf, and QMC.
    iso_pop = _JointDistPopulation(MvNormal(zeros(2), I), Uniform(0.0, 2.0))
    iso_iid = rand(MersenneTwister(1), iso_pop, 16)
    @test all(isfinite, logpdf(iso_pop, iso_iid))
    iso_draws = QuasiMonteCarlo.sample(2^12, iso_pop, sobol)
    @test keys(iso_draws) == (:x, :y, :z)
    @test all(isfinite, logpdf(iso_pop, iso_draws))
    @test mean(iso_draws.x) ≈ 0.0 atol = 1.0e-2
    @test mean(iso_draws.y) ≈ 0.0 atol = 1.0e-2
    @test cov(hcat(iso_draws.x, iso_draws.y)) ≈ [1.0 0.0; 0.0 1.0] atol = 3.0e-2
    @test mean(iso_draws.z) ≈ 1.0 atol = 5.0e-3
    @test_throws ArgumentError QuasiMonteCarlo.sample(
        8, iso_pop, QuasiMonteCarlo.SobolSample(); sites = (:x,)
    )

    # Correlated MvNormal preserves mean, covariance, and Rosenblatt coordinate ordering.
    μ = [1.5, -0.5]
    Σ = [2.0 0.9; 0.9 1.2]
    corr_pop = _JointDistPopulation(MvNormal(μ, Σ), Uniform(-1.0, 1.0))
    corr_draws = QuasiMonteCarlo.sample(
        2^12,
        corr_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(321))
        )
    )
    @test all(isfinite, logpdf(corr_pop, corr_draws))
    @test [mean(corr_draws.x), mean(corr_draws.y)] ≈ μ atol = 2.0e-2
    @test cov(hcat(corr_draws.x, corr_draws.y)) ≈ Σ atol = 5.0e-2

    # Boundary clamping at u = 0 or 1 stays finite for unbounded Normal and MvNormal.
    x_edge, y_edge = transform_component(MvNormal(μ, Σ), [0.0 1.0; 0.0 1.0])
    @test all(isfinite, x_edge) && all(isfinite, y_edge)
    (n_edge,) = transform_component(Normal(0.0, 1.0), [0.0 1.0])
    @test all(isfinite, n_edge)

    # MvNormalCanon, MvLogNormal, and Product work out of the box.
    canon = MvNormalCanon([1.0, -2.0], [2.0 0.5; 0.5 1.5])
    canon_pop = _JointDistPopulation(canon, Uniform(0.0, 1.0))
    canon_draws = QuasiMonteCarlo.sample(
        2^11,
        canon_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(456))
        )
    )
    @test all(isfinite, logpdf(canon_pop, canon_draws))
    @test [mean(canon_draws.x), mean(canon_draws.y)] ≈ mean(canon) atol = 2.0e-2
    @test cov(hcat(canon_draws.x, canon_draws.y)) ≈ cov(canon) atol = 4.0e-2

    mln = MvLogNormal(MvNormal([0.0, 0.2], [0.1 0.02; 0.02 0.15]))
    mln_pop = _JointDistPopulation(mln, Uniform(0.0, 1.0))
    mln_draws = QuasiMonteCarlo.sample(
        2^11,
        mln_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(654))
        )
    )
    @test all(>(0.0), mln_draws.x) && all(>(0.0), mln_draws.y)
    @test all(isfinite, logpdf(mln_pop, mln_draws))
    @test [mean(mln_draws.x), mean(mln_draws.y)] ≈ mean(mln) atol = 3.0e-2

    prod_dist = product_distribution([Uniform(-1.0, 3.0), Normal(2.0, 0.5)])
    prod_pop = _JointDistPopulation(prod_dist, Uniform(0.0, 1.0))
    prod_draws = QuasiMonteCarlo.sample(
        2^11,
        prod_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(789))
        )
    )
    @test all(isfinite, logpdf(prod_pop, prod_draws))
    @test mean(prod_draws.x) ≈ 1.0 atol = 1.0e-2
    @test mean(prod_draws.y) ≈ 2.0 atol = 1.0e-2
    @test var(prod_draws.y) ≈ 0.25 atol = 2.0e-2

    # Custom joint component extending transform_component plugs into QuasiMonteCarlo.sample.
    custom_pop = _JointDistPopulation(_CustomSumPair(), Uniform(0.0, 1.0))
    custom_draws = QuasiMonteCarlo.sample(
        2^10,
        custom_pop,
        QuasiMonteCarlo.SobolSample(;
            R = QuasiMonteCarlo.OwenScramble(; base = 2, rng = MersenneTwister(101))
        )
    )
    @test keys(custom_draws) == (:x, :y, :z)
    @test all(0.0 .<= custom_draws.x .<= 1.0)
    @test all(custom_draws.x .<= custom_draws.y .<= custom_draws.x .+ 1.0)
    @test mean(custom_draws.x) ≈ 0.5 atol = 5.0e-3
    @test mean(custom_draws.y) ≈ 1.0 atol = 5.0e-3

    # Unextended custom joint distributions fail clearly on the public transform_component hook.
    unsupported_pop = _JointDistPopulation(_UnsupportedJoint(), Uniform(0.0, 1.0))
    @test_throws MethodError QuasiMonteCarlo.sample(
        8, unsupported_pop, QuasiMonteCarlo.SobolSample()
    )

    # Dimension validation catches row/column/length mismatches.
    @test_throws DimensionMismatch transform_component(Normal(), zeros(2, 4))
    @test_throws DimensionMismatch transform_component(MvNormal(zeros(2), I), zeros(3, 4))
    @test_throws DimensionMismatch transform_component(
        OrderedUniformSourceMassPair(; low = 1.0, high = 2.0), zeros(1, 4)
    )
    @test_throws DimensionMismatch QuasiMonteCarlo.sample(
        8,
        _JointDistPopulation(_BadColumnCountJoint(), Uniform(0.0, 1.0)),
        QuasiMonteCarlo.SobolSample()
    )
    @test_throws DimensionMismatch QuasiMonteCarlo.sample(
        8,
        _JointDistPopulation(_BadColumnLengthJoint(), Uniform(0.0, 1.0)),
        QuasiMonteCarlo.SobolSample()
    )
end

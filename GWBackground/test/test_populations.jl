using Test
using ForwardDiff
using GWBackground
using Distributions: cdf, insupport, logpdf, Normal, quantile
using Random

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

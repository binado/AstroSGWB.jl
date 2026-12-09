using Test
using GWBackground
using Distributions: cdf, insupport, logpdf, Normal, quantile
using Random

@testset "ordered mass, spin, tide, and cosine laws" begin
    uniform = OrderedUniformMassPair(; minimum_mass = 1.1, mass_width = 1.4)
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
    pop = COBA{OrderedUniformMassPair}()
    Λ = (minimum_mass = 1.0, mass_width = 1.5)
    samples = rand(MersenneTwister(2), pop, Λ, 8)
    @test length(samples.source_frame_mass_1) == 8
    @test all(samples.source_frame_mass_1 .>= samples.source_frame_mass_2)
    @test all(abs.(samples.spin_1z) .<= 0.05)
    @test all(0 .<= samples.lambda_1 .<= 2000)
    full = logpdf(pop, Λ, samples)
    masses = logpdf(pop, Λ, samples; sites = (:source_frame_mass_1, :source_frame_mass_2))
    @test all(isfinite, full)
    @test all(full .< masses)
    outside = merge(samples, (source_frame_mass_2 = fill(10.0, 8),))
    @test all(logpdf(pop, Λ, outside) .== -Inf)
end

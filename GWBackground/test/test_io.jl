using Test
using GWBackground

if !@isdefined parity_catalog
    include(joinpath(@__DIR__, "parity_test_cache.jl"))
end

const _TEST_LOAD_DETS = [Detector("H1"), Detector("L1")]

function _load_variant(variant::Symbol)
    return parity_problem_context(variant, _TEST_LOAD_DETS)
end

@testset "in-memory catalog carries samples and polarization power" begin
    catalog = parity_catalog(:importance_context)
    @test catalog isa SGWBCatalog
    @test catalog.frequencies == [0.0, 20.0, 40.0]
    @test catalog.polarization_power ≈ Float64[0.0 0.0; 1.0 1.5; 2.0 2.5]
    @test catalog.samples.redshift ≈ [0.1, 0.2]
    @test catalog.samples.luminosity_distance ≈ [430.0, 880.0]
    @test size(catalog.polarization_power, 2) == 2
    @test size(catalog.polarization_power, 1) == 3
end

@testset "average_mode is derived from the inclination column" begin
    @test average_mode(parity_catalog(:importance_context)) === AnalyticInclination()
    @test average_mode(parity_catalog(:sampled_inclination)) === CatalogInclination()

    # A catalog with no `inclination` column falls back to the face-on convention.
    no_column = SGWBCatalog(
        [0.0, 1.0], zeros(2, 2), (redshift = [0.1, 0.2],),
        "IMRPhenomPV2"
    )
    @test_logs (:warn, r"no `inclination` column") average_mode(no_column)
    @test average_mode(no_column) === AnalyticInclination()

    nan_inclination = SGWBCatalog(
        [0.0, 1.0], zeros(2, 2), (inclination = [0.0, NaN],), "IMRPhenomPV2"
    )
    @test_throws ArgumentError average_mode(nan_inclination)
end

@testset "SGWBCatalog validates its shapes" begin
    @test_throws DimensionMismatch SGWBCatalog(
        [0.0, 1.0, 2.0], zeros(2, 2), (redshift = [0.1, 0.2],), "x"
    )
    @test_throws DimensionMismatch SGWBCatalog(
        [0.0, 1.0], zeros(2, 2), (redshift = [0.1],), "x"
    )
    @test_throws ArgumentError SGWBCatalog(
        [1.0, 0.5], zeros(2, 2), (redshift = [0.1, 0.2],), "x"
    )
    @test_throws ArgumentError SGWBCatalog(
        [0.0, 1.0], [0.0 NaN; 0.0 0.0], (redshift = [0.1, 0.2],), "x"
    )
end

@testset "catalog inputs are explicit" begin
    loaded = _load_variant(:importance_context)

    @test redshift(loaded.samples) ≈ [0.1, 0.2]
    @test loaded.samples.luminosity_distance ≈ [430.0, 880.0]
    @test loaded.polarization_power ≈ Float64[1.0 1.5; 2.0 2.5]

    Λ = loaded.fiducials
    @test Λ.H0 == 67.0
    @test Λ.Ωm == 0.315
    @test Λ.Ξ₀ == 1.0
    @test Λ.γ == 2.7
end

@testset "parity context constructs catalog and observation data" begin
    loaded = _load_variant(:importance_context)

    @test all(isfinite, loaded.samples.luminosity_distance)
    @test all(>(0), loaded.samples.luminosity_distance)

    @test loaded.frequencies ≈ [20.0, 40.0]
    @test length(loaded.effective_psd) == length(loaded.frequencies)
    @test loaded.observation_time == 1.0
    @test year_to_second(loaded.observation_time) ≈ 365.25 * 24 * 3600
end

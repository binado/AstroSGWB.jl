using FrequencyDomainWaveforms: IMRPhenomD, IMRPhenomXAS, TaylorF2
using GWBackground: polarization_power, supports_tidal_parameters, waveform_parameters
using Test

const _FREQUENCIES = range(20.0; step = 4.0, length = 16)

function _source(; distance = 100.0, lambda_1 = 0.0, lambda_2 = 0.0, theta_jn = 0.0)
    return (;
        mass_1 = 36.0,
        mass_2 = 29.0,
        luminosity_distance = distance,
        theta_jn,
        phase = 0.2,
        a_1 = 0.1,
        a_2 = 0.0,
        tilt_1 = 0.0,
        tilt_2 = 0.0,
        lambda_1,
        lambda_2,
    )
end

@testset "face-on intensity from native IMR waveforms" begin
    for generator in (TaylorF2(), IMRPhenomD(), IMRPhenomXAS())
        @test supports_tidal_parameters(generator) == false
        power = polarization_power(_FREQUENCIES, (_source(),), generator)
        @test size(power) == (length(_FREQUENCIES), 1)
        @test all(isfinite, power)
        @test any(power .> 0)
        near = polarization_power(_FREQUENCIES, (_source(; distance = 100.0),), generator)
        far = polarization_power(_FREQUENCIES, (_source(; distance = 200.0),), generator)
        positive = near[:, 1] .> 0
        @test far[positive, 1] ≈ near[positive, 1] ./ 4 rtol = 1.0e-8
        @test_throws ArgumentError polarization_power(
            _FREQUENCIES, (_source(; lambda_1 = 400.0),), generator
        )
    end
end

@testset "zero tides are omitted and face-on is the default" begin
    generator = TaylorF2()
    bare = (; mass_1 = 36.0, mass_2 = 29.0, luminosity_distance = 100.0)
    with_zeros = merge(bare, (; lambda_1 = 0.0, lambda_2 = 0.0))
    @test waveform_parameters(bare, generator) == waveform_parameters(with_zeros, generator)
    @test waveform_parameters(bare, generator).theta_jn == 0.0
    face = polarization_power(_FREQUENCIES, (bare,), generator)
    edge = polarization_power(_FREQUENCIES, ((; bare..., theta_jn = π / 2),), generator)
    @test sum(face) > sum(edge)
end

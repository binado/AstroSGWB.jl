# Face-on polarization power from GravitationalWaves.jl's native frequency-domain
# generators. The approximants themselves stay upstream. Tidal deformabilities are
# forwarded only once a generator accepts them (GravitationalWaves.jl#72).

"""
    supports_tidal_parameters(generator) -> Bool

Whether `hphc_fd` accepts `lambda_1` and `lambda_2`. The native aligned-spin
generators do not: `TaylorF2`'s docstring says tidal parameters are not supported,
and the same is true of `IMRPhenomD` and `IMRPhenomXAS`. A generator added for
NRTidalv3 should define this as `true`.
"""
supports_tidal_parameters(::AbstractWaveformGenerator) = false

"""
    waveform_parameters(source, generator) -> NamedTuple

Bilby names for one source. `theta_jn` is taken from `theta_jn` or, failing that, from
`inclination`; with neither it defaults to face-on (`0`). `phase` defaults to `0`. Columns
this function cannot map (`spin_1z`, `spin_2z`) throw rather than being dropped, since a
silently non-spinning waveform is a wrong answer. Nonzero `lambda_1` or `lambda_2` are passed through when
[`supports_tidal_parameters`](@ref) is true, and rejected otherwise.
"""
function waveform_parameters(source::NamedTuple, generator::AbstractWaveformGenerator)
    for key in (:spin_1z, :spin_2z)
        haskey(source, key) && throw(
            ArgumentError(
                "source column `$key` is not forwarded to the waveform generator; " *
                    "provide bilby-style `a_1`, `a_2`, `tilt_1`, `tilt_2` instead"
            )
        )
    end
    params = (;
        mass_1 = source.mass_1,
        mass_2 = source.mass_2,
        luminosity_distance = source.luminosity_distance,
        theta_jn = get(source, :theta_jn, get(source, :inclination, 0.0)),
        phase = get(source, :phase, 0.0),
    )
    for key in (:a_1, :a_2, :tilt_1, :tilt_2, :phi_12, :phi_jl)
        if haskey(source, key)
            params = merge(params, NamedTuple{(key,)}((source[key],)))
        end
    end
    lambda_1 = get(source, :lambda_1, 0.0)
    lambda_2 = get(source, :lambda_2, 0.0)
    if supports_tidal_parameters(generator)
        return merge(params, (; lambda_1, lambda_2))
    elseif !iszero(lambda_1) || !iszero(lambda_2)
        throw(
            ArgumentError(
                "$(approximant(generator)) does not accept tidal parameters yet " *
                    "(GravitationalWaves.jl#72). lambda_1 and lambda_2 must be zero."
            )
        )
    end
    return params
end

"""
    polarization_power(frequencies, sources, generator) -> Matrix{Float64}

`|h₊|² + |hₓ|²` for each source, shape `(nfreq, nsource)`. `frequencies` is a
uniform `AbstractRange`. One `hphc_fd` evaluation per source.
"""
function polarization_power(
        frequencies::AbstractRange{<:Real},
        sources,
        generator::AbstractWaveformGenerator
    )
    freq_range = range(
        Float64(first(frequencies));
        step = Float64(step(frequencies)),
        length = length(frequencies)
    )
    nfreq = length(freq_range)
    out = Matrix{Float64}(undef, nfreq, length(sources))
    for (j, source) in enumerate(sources)
        polarizations = hphc_fd(freq_range, waveform_parameters(source, generator), generator)
        @inbounds for i in 1:nfreq
            out[i, j] = abs2(polarizations[i, 1]) + abs2(polarizations[i, 2])
        end
    end
    return out
end

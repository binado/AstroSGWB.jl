function frequency_bin_width(frequencies::AbstractVector{<:Real})
    f = Float64.(collect(frequencies))
    length(f) >= 2 || throw(ArgumentError("at least two frequency bins are required"))
    df = f[2] - f[1]
    for k in 2:length(f)
        d = f[k] - f[k - 1]
        tol = 1e-6 * max(abs(df), 1.0)
        abs(d - df) > tol && throw(
            ArgumentError("frequencies must be uniformly spaced for gaussian_bin_scale"),
        )
    end
    return df
end

function gaussian_bin_scale(;
        effective_psd::AbstractVector{<:Real},
        frequencies::AbstractVector{<:Real},
        observation_time_sec::Real
)
    df = frequency_bin_width(frequencies)
    # S_eff / sqrt(2 T Δf), with T in seconds.
    return effective_psd ./ sqrt.(2.0 * observation_time_sec * df)
end

"""
    pair_cross_power_std(psd_a, psd_b, frequencies; observation_time) -> Vector{Float64}

``\\sigma_{ab,i} = \\sqrt{S_a S_b} / ((2/5) \\sqrt{2 T \\Delta f})``. `observation_time` is in years.
"""
function pair_cross_power_std(
        psd_a::AbstractVector{<:Real},
        psd_b::AbstractVector{<:Real},
        frequencies::AbstractVector{<:Real};
        observation_time::Real
)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    df = frequency_bin_width(frequencies)
    duration = observation_time * SECONDS_PER_YEAR
    scale = (2 / 5) * sqrt(2 * duration * df)
    return @. sqrt(psd_a * psd_b) / scale
end

"""
    network_cross_power_std(effective_psd, frequencies; observation_time) -> Vector{Float64}

``\\sigma_i = S_{\\mathrm{eff}} / \\sqrt{2 T \\Delta f}``. `observation_time` is in years and is
converted to seconds once, at this boundary.
"""
function network_cross_power_std(
        effective_psd::AbstractVector{<:Real},
        frequencies::AbstractVector{<:Real};
        observation_time::Real
)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    return gaussian_bin_scale(;
        effective_psd = effective_psd,
        frequencies = frequencies,
        observation_time_sec = observation_time * SECONDS_PER_YEAR
    )
end

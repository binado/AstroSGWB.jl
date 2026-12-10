"""
    draw_event_pool(rng, population::COBA, redshift_distribution::RedshiftDistribution, n)

Draw a pool of `n` independent BNS events and return `(; sources, observer_rate_hz)`.
The observer-frame rate in events per second is integrated over the same redshift
window used for the draws.

The columnar `sources` contains the source-frame masses in solar masses, aligned
spins, dimensionless tidal deformabilities, and inclination sampled from `population`.
It also contains `redshift`, `luminosity_distance` (the gravitational-wave distance in
Mpc), `right_ascension`, `declination`, `polarization_angle`, and `coa_phase`.
All angles are in radians. Sky positions are isotropic, polarization angles are
uniform on `[0, π)`, and coalescence phases are uniform on `[0, 2π)`.
"""
function draw_event_pool(
        rng::AbstractRNG,
        population::COBA,
        redshift_distribution::RedshiftDistribution,
        n::Integer
    )
    observer_rate_hz = total_merger_rate(redshift_distribution)
    isfinite(observer_rate_hz) && observer_rate_hz > 0 ||
        throw(ArgumentError("observer-frame merger rate must be finite and positive"))

    intrinsic = rand(rng, population, n)
    redshift = rand(rng, redshift_distribution, n)
    sources = (;
        intrinsic...,
        redshift,
        luminosity_distance = gw_luminosity_distance.(Ref(redshift_distribution), redshift),
        right_ascension = 2π .* rand(rng, n),
        declination = asin.(2 .* rand(rng, n) .- 1),
        polarization_angle = π .* rand(rng, n),
        coa_phase = 2π .* rand(rng, n),
    )
    return (; sources, observer_rate_hz)
end

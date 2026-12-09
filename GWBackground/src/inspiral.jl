# Closed-form Newtonian inspiral background. This is a spectrum, not a waveform:
# the mass moment of a uniform ordered component-mass density is elementary, and
# the redshift integral is Gauss–Legendre in redshift.

const _GIGAPARSEC = 1000 * MEGAPARSEC

const _ASTROPHYSICAL_STRAIN_COEFFICIENT = 2 *
                                          (GRAVITATIONAL_CONSTANT * SOLAR_MASS)^(5 / 3) /
                                          (3 * π^(1 / 3) * SPEED_OF_LIGHT^2 *
                                           _GIGAPARSEC^3 *
                                           SECONDS_PER_YEAR)

"""`ϕ(M, x) = M^(11/3)/44 − (3/10) x² M^(5/3) + (1/2) x³ M^(2/3)`."""
function _uniform_phi(total_mass::Real, component_mass::Real)
    return total_mass^(11 / 3) / 44 -
           (3 / 10) * component_mass^2 * total_mass^(5 / 3) +
           (1 / 2) * component_mass^3 * total_mass^(2 / 3)
end

"""
    uniform_cumulative_mass_moment(total_mass; minimum_component_mass, maximum_component_mass)

Cumulative chirp-mass moment `C(M)` of the ordered uniform density
`2 / (mmax − mmin)²` on `mmin ≤ m2 ≤ m1 ≤ mmax`. Zero at and below `2 mmin`,
and the full moment at and above `2 mmax`.
"""
function uniform_cumulative_mass_moment(
        total_mass::AbstractArray{<:Real};
        minimum_component_mass::Real,
        maximum_component_mass::Real
)
    maximum_component_mass > minimum_component_mass ||
        throw(ArgumentError("maximum_component_mass must exceed minimum_component_mass"))
    lower = 2 * minimum_component_mass
    transition = minimum_component_mass + maximum_component_mass
    upper = 2 * maximum_component_mass
    clipped = clamp.(total_mass, lower, upper)
    origin = _uniform_phi(lower, minimum_component_mass)
    below = _uniform_phi.(clipped, minimum_component_mass) .- origin
    above = (_uniform_phi(transition, minimum_component_mass) - origin) .+
            _uniform_phi(transition, maximum_component_mass) .-
            _uniform_phi.(clipped, maximum_component_mass)
    density = 2 / (maximum_component_mass - minimum_component_mass)^2
    moment = density .* ifelse.(clipped .<= transition, below, above)
    return ifelse.(total_mass .<= lower, zero.(moment), moment)
end

function uniform_cumulative_mass_moment(
        total_mass::Real;
        minimum_component_mass::Real,
        maximum_component_mass::Real
)
    return only(uniform_cumulative_mass_moment(
        [float(total_mass)]; minimum_component_mass, maximum_component_mass))
end

function _redshift_quadrature(minimum_redshift, maximum_redshift, order)
    0 <= minimum_redshift < maximum_redshift ||
        throw(ArgumentError("redshift bounds must satisfy 0 <= minimum < maximum"))
    order > 0 || throw(ArgumentError("redshift_quadrature_order must be positive"))
    nodes, weights = gausslegendre(order)
    midpoint = (maximum_redshift + minimum_redshift) / 2
    half = (maximum_redshift - minimum_redshift) / 2
    return midpoint .+ half .* nodes, half .* weights
end

"""
    uniform_prior_mass_moments(frequencies; minimum_redshift, maximum_redshift,
        minimum_component_mass, maximum_component_mass, alpha=ISCO_ALPHA,
        redshift_quadrature_order=64)

`C(U)` at the cutoff total mass `U = alpha / (f (1 + z) t_⊙)` on the redshift
Gauss–Legendre nodes. Shape `(frequency, redshift_node)`.
"""
function uniform_prior_mass_moments(
        frequencies::AbstractVector{<:Real};
        minimum_redshift::Real,
        maximum_redshift::Real,
        minimum_component_mass::Real,
        maximum_component_mass::Real,
        alpha::Real = ISCO_ALPHA,
        redshift_quadrature_order::Integer = 64
)
    all(>(0), frequencies) || throw(ArgumentError("frequencies must be positive"))
    alpha > 0 || throw(ArgumentError("alpha must be positive"))
    redshift, _ = _redshift_quadrature(
        minimum_redshift, maximum_redshift, redshift_quadrature_order)
    cutoff = [alpha / (frequency * (1 + z) * SOLAR_MASS_IN_SECONDS)
              for frequency in frequencies, z in redshift]
    return uniform_cumulative_mass_moment(
        cutoff; minimum_component_mass, maximum_component_mass)
end

"""
    InspiralBackground(merger_rate; minimum_redshift, maximum_redshift,
        minimum_component_mass, maximum_component_mass, alpha=ISCO_ALPHA,
        redshift_quadrature_order=64)

Closed-form inspiral spectrum for a uniform ordered component-mass population.
`merger_rate(redshift, Λ)` returns the source-frame rate density in Gpc⁻³ yr⁻¹.
"""
struct InspiralBackground{F}
    merger_rate::F
    minimum_redshift::Float64
    maximum_redshift::Float64
    minimum_component_mass::Float64
    maximum_component_mass::Float64
    alpha::Float64
    redshift_quadrature_order::Int
end

function InspiralBackground(
        merger_rate;
        minimum_redshift::Real,
        maximum_redshift::Real,
        minimum_component_mass::Real,
        maximum_component_mass::Real,
        alpha::Real = ISCO_ALPHA,
        redshift_quadrature_order::Integer = 64
)
    return InspiralBackground(
        merger_rate,
        Float64(minimum_redshift),
        Float64(maximum_redshift),
        Float64(minimum_component_mass),
        Float64(maximum_component_mass),
        Float64(alpha),
        Int(redshift_quadrature_order)
    )
end

"""
    spectral_density(model::InspiralBackground, frequencies, Λ) -> Vector{Float64}

One-sided strain spectral density in Hz⁻¹,

`S_h(f) = C_astro / H0_si * f^(-7/3) * Σ_a w_a R(z_a) / (E(z_a) (1+z_a)^(4/3)) * C(U_fa)`.
"""
function spectral_density(
        model::InspiralBackground,
        frequencies::AbstractVector{<:Real},
        Λ::NamedTuple
)
    redshift, weights = _redshift_quadrature(
        model.minimum_redshift, model.maximum_redshift, model.redshift_quadrature_order)
    moments = uniform_prior_mass_moments(
        frequencies;
        minimum_redshift = model.minimum_redshift,
        maximum_redshift = model.maximum_redshift,
        minimum_component_mass = model.minimum_component_mass,
        maximum_component_mass = model.maximum_component_mass,
        alpha = model.alpha,
        redshift_quadrature_order = model.redshift_quadrature_order
    )
    cosmology = FlatLCDM(Λ.H0, Λ.Ωm)
    rate = model.merger_rate(redshift, Λ)
    length(rate) == length(redshift) ||
        throw(DimensionMismatch("merger_rate must return one value per redshift node"))
    integrand = [weights[node] * rate[node] /
                 (E(cosmology, redshift[node]) * (1 + redshift[node])^(4 / 3))
                 for node in eachindex(redshift)]
    contracted = moments * integrand
    coefficient = _ASTROPHYSICAL_STRAIN_COEFFICIENT / hubble_constant_si(Λ.H0)
    return coefficient .* frequencies .^ (-7 / 3) .* contracted
end

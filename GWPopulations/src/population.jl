"""
    AbstractPopulation

Supertype for intrinsic source populations defined as an ordered sequence of independent
univariate or joint site distributions.

Subtypes implement [`population_components`](@ref) returning a tuple of `site => dist` or
`(site_1, site_2, ...) => dist` pairs in canonical order (leading sites receive the leading
coordinates in quasi-Monte Carlo nets). From that definition, `AbstractPopulation` provides:

- [`population_sites`](@ref): canonical tuple of all site names.
- `Random.rand([rng], pop, n)`: i.i.d. pseudo-random draws as a `NamedTuple`.
- `Distributions.logpdf(pop, samples; sites)`: sum of log densities over the requested sites.
- `QuasiMonteCarlo.sample(n, pop, alg; sites)`: quasi-Monte Carlo or random draws mapped
  from the unit hypercube via [`transform_component`](@ref).
"""
abstract type AbstractPopulation end

_component_sites(site::Symbol) = (site,)
_component_sites(sites::Tuple{Vararg{Symbol}}) = sites

"""
    population_components(pop::AbstractPopulation) -> Tuple

Ordered tuple of `site => dist` (1D) or `(site_1, ..., site_k) => dist` (joint) pairs
defining `pop`. Leading components receive the leading coordinates in QMC sequences.
"""
function population_components(pop::AbstractPopulation)
    throw(MethodError(population_components, (pop,)))
end

"""
    population_sites(pop::AbstractPopulation) -> Tuple{Vararg{Symbol}}

Canonical tuple of all site names in `pop`, in component order.
"""
function population_sites(pop::AbstractPopulation)
    return Tuple(
        Iterators.flatten(_component_sites(first(component)) for component in population_components(pop))
    )
end

function _rand_component(rng::AbstractRNG, dist::UnivariateDistribution, n::Integer)
    return (Float64.(rand(rng, dist, n)),)
end

function _rand_component(rng::AbstractRNG, dist::MultivariateDistribution, n::Integer)
    d = length(dist)
    cols = ntuple(_ -> Vector{Float64}(undef, n), d)
    for i in 1:n
        draw = rand(rng, dist)
        for j in 1:d
            cols[j][i] = draw[j]
        end
    end
    return cols
end

"""
    rand([rng], pop::AbstractPopulation, n) -> NamedTuple

Draw `n` independent pseudo-random samples from `pop`. Columns are `population_sites(pop)`.
"""
function Random.rand(rng::AbstractRNG, pop::AbstractPopulation, n::Integer)
    n >= 0 || throw(ArgumentError("n must be non-negative"))
    cols = Vector{Vector{Float64}}()
    for (_, dist) in population_components(pop)
        append!(cols, _rand_component(rng, dist, n))
    end
    return NamedTuple{population_sites(pop)}(Tuple(cols))
end

function Random.rand(pop::AbstractPopulation, n::Integer)
    return rand(Random.default_rng(), pop, n)
end

_validate_sample_count(n::Integer, ::QuasiMonteCarlo.SamplingAlgorithm) =
    n > 0 || throw(ArgumentError("n must be positive, got $n"))

function _validate_sample_count(n::Integer, ::QuasiMonteCarlo.SobolSample)
    (n > 0 && ispow2(n)) || throw(
        ArgumentError("n must be a positive power of two for SobolSample, got $n")
    )
    return nothing
end

function _validate_known_sites(pop::AbstractPopulation, sites::Tuple)
    isempty(sites) && throw(ArgumentError("sites must name at least one population site"))
    valid = population_sites(pop)
    unknown = filter(site -> !(site in valid), collect(sites))
    isempty(unknown) || throw(
        ArgumentError("unknown population sites: $(join(unknown, ", "))")
    )
    return valid
end

function _validate_sampling_sites(pop::AbstractPopulation, sites::Tuple)
    valid = _validate_known_sites(pop, sites)
    allunique(sites) || throw(ArgumentError("sites must not contain duplicate names"))
    for (key, _) in population_components(pop)
        group = _component_sites(key)
        present = count(in(sites), group)
        if present != 0 && present != length(group)
            throw(
                ArgumentError(
                    "$(join(group, ", ")) form a joint site group and must be requested together"
                )
            )
        end
    end
    return Tuple(site for site in valid if site in sites)
end

function _check_transform_rows(dist, u::AbstractMatrix{<:Real}, expected::Integer)
    size(u, 1) == expected || throw(
        DimensionMismatch(
            "expected $expected unit-hypercube row(s) for $(typeof(dist)), got $(size(u, 1))"
        )
    )
    return nothing
end

function _univariate_quantile(dist::UnivariateDistribution, u::AbstractVector{<:Real})
    lo = isfinite(minimum(dist)) ? 0.0 : eps(Float64)
    hi = isfinite(maximum(dist)) ? 1.0 : 1.0 - eps(Float64)
    if lo == 0.0 && hi == 1.0
        return Float64.(quantile.(Ref(dist), u))
    end
    return Float64.(quantile.(Ref(dist), clamp.(u, lo, hi)))
end

_unwhiten_mvnormal(dist::MvNormal, z::AbstractMatrix{<:Real}) =
    Distributions.unwhiten(dist.Σ, z)

_unwhiten_mvnormal(dist::AbstractMvNormal, z::AbstractMatrix{<:Real}) =
    Distributions.unwhiten(cov(dist), z)

"""
    transform_component(dist, u::AbstractMatrix{<:Real}) -> Tuple{Vararg{Vector{Float64}}}

Map a `d × n` matrix `u` of unit-hypercube coordinates in `[0, 1]^d` to a tuple of `d`
sample vectors of length `n` distributed according to `dist` (where `d = length(dist)`).

Built-in methods cover `UnivariateDistribution`, `AbstractMvNormal`, `MvLogNormal`,
`Product`, [`OrderedUniformSourceMassPair`](@ref), and [`OrderedGaussianMassPair`](@ref).
Custom joint component distributions can support `QuasiMonteCarlo.sample` on any
[`AbstractPopulation`](@ref) by extending this function.
"""
function transform_component(dist, u::AbstractMatrix{<:Real})
    throw(MethodError(transform_component, (dist, u)))
end

function transform_component(dist::UnivariateDistribution, u::AbstractMatrix{<:Real})
    _check_transform_rows(dist, u, 1)
    return (_univariate_quantile(dist, @view(u[1, :])),)
end

function transform_component(dist::AbstractMvNormal, u::AbstractMatrix{<:Real})
    d = length(dist)
    _check_transform_rows(dist, u, d)
    lo = eps(Float64)
    hi = 1.0 - eps(Float64)
    std_normal = Normal()
    # Clamp strictly inside (0, 1) so 32-bit scrambled nets hitting 0.0 stay finite.
    z = quantile.(Ref(std_normal), clamp.(u, lo, hi))
    x = _unwhiten_mvnormal(dist, z) .+ mean(dist)
    return Tuple(Float64.(x[j, :]) for j in 1:d)
end

function transform_component(dist::MvLogNormal, u::AbstractMatrix{<:Real})
    return map(col -> exp.(col), transform_component(dist.normal, u))
end

function transform_component(dist::Product, u::AbstractMatrix{<:Real})
    d = length(dist)
    _check_transform_rows(dist, u, d)
    return Tuple(_univariate_quantile(dist.v[j], @view(u[j, :])) for j in 1:d)
end

function transform_component(law::OrderedUniformSourceMassPair, u::AbstractMatrix{<:Real})
    _check_transform_rows(law, u, 2)
    u1 = @view u[1, :]
    u2 = @view u[2, :]
    primary = GWDistributions.MaxOfTwoUniforms(law.low, law.high - law.low)
    m1 = Float64.(quantile.(Ref(primary), u1))
    m2 = Float64.(@. law.low + (m1 - law.low) * u2)
    return (m1, m2)
end

function transform_component(law::OrderedGaussianMassPair, u::AbstractMatrix{<:Real})
    _check_transform_rows(law, u, 2)
    u1 = @view u[1, :]
    u2 = @view u[2, :]
    component = Normal(law.mass_mean, law.mass_sigma)
    lo = eps(Float64)
    hi = 1.0 - eps(Float64)
    # Clamp strictly inside (0, 1) so 32-bit scrambled nets hitting 0.0 stay finite.
    s1 = @. sqrt(clamp(u1, lo, hi))
    s2 = @. clamp(u2, lo, hi) * s1
    return (Float64.(quantile.(Ref(component), s1)), Float64.(quantile.(Ref(component), s2)))
end

"""
    QuasiMonteCarlo.sample(n, pop::AbstractPopulation,
        alg::QuasiMonteCarlo.SamplingAlgorithm; sites = population_sites(pop)) -> NamedTuple

Draw `n` samples from `pop` using a `QuasiMonteCarlo.SamplingAlgorithm`, such as
`SobolSample(; R = OwenScramble(; base = 2, rng))` for Owen-scrambled Sobol or
`RandomSample(rng)` for i.i.d. pseudo-random draws.

Unit-hypercube points are mapped onto each component of `pop` via
[`transform_component`](@ref) in canonical `population_sites(pop)` order, so leading
components always occupy the leading QMC coordinates. Pass a subset of `sites` to omit
unused coordinates (for example, omitting `:inclination` for a face-on catalog). For
`SobolSample`, `n` must be a positive power of two.
"""
function QuasiMonteCarlo.sample(
        n::Integer,
        pop::AbstractPopulation,
        alg::QuasiMonteCarlo.SamplingAlgorithm;
        sites::Tuple = population_sites(pop)
    )
    _validate_sample_count(n, alg)
    ordered_sites = _validate_sampling_sites(pop, sites)
    u = QuasiMonteCarlo.sample(n, length(ordered_sites), alg)
    cols = Vector{Vector{Float64}}()
    sizehint!(cols, length(ordered_sites))
    row = 1
    for (key, dist) in population_components(pop)
        group = _component_sites(key)
        if first(group) in ordered_sites
            d = length(group)
            transformed = transform_component(dist, @view(u[row:(row + d - 1), :]))
            length(transformed) == d || throw(
                DimensionMismatch(
                    "transform_component for $(typeof(dist)) returned $(length(transformed)) column(s), expected $d"
                )
            )
            for col in transformed
                length(col) == n || throw(
                    DimensionMismatch(
                        "transform_component for $(typeof(dist)) returned column of length $(length(col)), expected $n"
                    )
                )
                push!(cols, col isa Vector{Float64} ? col : Float64.(col))
            end
            row += d
        end
    end
    return NamedTuple{ordered_sites}(Tuple(cols))
end

function _logpdf_component(
        dist::UnivariateDistribution,
        group::Tuple{Symbol},
        samples::NamedTuple,
        ::Integer
    )
    return logpdf.(Ref(dist), getfield(samples, only(group)))
end

function _logpdf_component(
        dist::GWDistributions.SourceMassPairDistribution,
        group::Tuple{Symbol, Symbol},
        samples::NamedTuple,
        n::Integer
    )
    c1 = getfield(samples, group[1])
    c2 = getfield(samples, group[2])
    return [logpdf(dist, (c1[i], c2[i])) for i in 1:n]
end

function _logpdf_component(
        dist::MultivariateDistribution,
        group::NTuple{K, Symbol},
        samples::NamedTuple,
        n::Integer
    ) where {K}
    cols = ntuple(j -> getfield(samples, group[j]), Val(K))
    return [logpdf(dist, [cols[j][i] for j in 1:K]) for i in 1:n]
end

function _population_sample_count(pop::AbstractPopulation, samples::NamedTuple, sites::Tuple)
    _validate_known_sites(pop, sites)
    needed = Symbol[]
    for (key, _) in population_components(pop)
        group = _component_sites(key)
        if any(in(sites), group)
            append!(needed, group)
        end
    end
    missing_sites = filter(site -> !haskey(samples, site), needed)
    isempty(missing_sites) || throw(
        ArgumentError(
            "samples are missing requested population sites: $(join(missing_sites, ", "))"
        )
    )
    lengths = unique(length(getfield(samples, site)) for site in needed)
    length(lengths) == 1 || throw(
        DimensionMismatch(
            "requested population site columns have different lengths: $(sort(lengths))"
        )
    )
    return only(lengths)
end

"""
    logpdf(pop::AbstractPopulation, samples; sites = population_sites(pop)) -> Vector

Sum of log densities of the requested sites. Multi-site joint components are scored once
when any site in the group is requested (and require all columns of that group to be present
in `samples`). A sample outside a requested site contributes `-Inf`.
"""
function Distributions.logpdf(
        pop::AbstractPopulation,
        samples::NamedTuple;
        sites::Tuple = population_sites(pop)
    )
    n = _population_sample_count(pop, samples, sites)
    terms = (
        _logpdf_component(dist, _component_sites(key), samples, n)
            for (key, dist) in population_components(pop)
            if any(in(sites), _component_sites(key))
    )
    return reduce(+, terms; init = zeros(Float64, n))
end

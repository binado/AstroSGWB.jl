"""
    Population

A source population: a `Distributions.ProductNamedTupleDistribution`, that is, a product of
independent univariate or multivariate laws, one per named entry. Build one with
[`population`](@ref) or `Distributions.product_distribution(nt::NamedTuple)`.

Each sample is a flat `NamedTuple` of columns: a univariate entry `k` gives column `k`, and a
`d`-dimensional entry `k` gives columns `k_1, …, k_d` (see [`colnames`](@ref)). Entry order is
column order and quasi-Monte Carlo coordinate order.
"""
const Population = Distributions.ProductNamedTupleDistribution

"""
    population(; entries...) -> Population

Product of independent laws keyed by name, in keyword order.
"""
population(; entries...) = product_distribution(NamedTuple(entries))

"""
    combine(a::Population, b::Population) -> Population

Product of the entries of `a` followed by those of `b`. The entry names must be disjoint.
"""
function combine(a::Population, b::Population)
    shared = intersect(keys(a.dists), keys(b.dists))
    isempty(shared) || throw(ArgumentError("populations share entries: $(join(shared, ", "))"))
    return product_distribution(merge(a.dists, b.dists))
end

"""
    subpopulation(pop::Population, names::Tuple{Vararg{Symbol}}) -> Population

The entries `names` of `pop`, kept in `pop`'s order so that quasi-Monte Carlo draws use the
same leading coordinates as the full population.
"""
function subpopulation(pop::Population, names::Tuple{Vararg{Symbol}})
    isempty(names) && throw(ArgumentError("select at least one entry"))
    unknown = setdiff(names, keys(pop.dists))
    isempty(unknown) || throw(ArgumentError("unknown entries: $(join(unknown, ", "))"))
    ordered = filter(in(names), keys(pop.dists))
    return product_distribution(NamedTuple{ordered}(pop.dists))
end

_colnames(name::Symbol, ::UnivariateDistribution) = (name,)
_colnames(name::Symbol, dist::MultivariateDistribution) =
    ntuple(i -> Symbol(name, :_, i), length(dist))

"""
    colnames(pop::Population) -> Tuple{Vararg{Symbol}}

Column names of a sample of `pop`: `k` for a univariate entry `k`, `k_1, …, k_d` for a
`d`-dimensional one.
"""
function colnames(pop::Population)
    names = foldl(pairs(pop.dists); init = ()) do acc, (name, dist)
        (acc..., _colnames(name, dist)...)
    end
    allunique(names) || throw(ArgumentError("entry names give duplicate columns: $names"))
    return names
end

# `d × n` blocks, one per entry, to a flat NamedTuple of columns.
_block(x::AbstractVector) = reshape(x, 1, :)
_block(x::AbstractMatrix) = x

function _columns(pop::Population, blocks::Tuple)
    rows = foldl(blocks; init = ()) do acc, X
        (acc..., (X[i, :] for i in axes(X, 1))...)
    end
    return NamedTuple{colnames(pop)}(rows)
end

"""
    draw([rng], pop::Population, n) -> NamedTuple
    draw(alg::QuasiMonteCarlo.SamplingAlgorithm, pop::Population, n) -> NamedTuple

`n` samples of `pop` as columns named by [`colnames`](@ref).

With an `AbstractRNG`, the draws are i.i.d. With a `SamplingAlgorithm`, such as
`SobolSample(; R = OwenScramble(; base = 2, rng))`, points of the unit hypercube are mapped
onto each entry by [`unit_transform`](@ref), the leading entries taking the leading
coordinates. `SobolSample` needs `n` to be a positive power of two.
"""
function draw(rng::AbstractRNG, pop::Population, n::Integer)
    n >= 0 || throw(ArgumentError("n must be non-negative, got $n"))
    return _columns(pop, map(dist -> _block(rand(rng, dist, n)), values(pop.dists)))
end

draw(pop::Population, n::Integer) = draw(Random.default_rng(), pop, n)

_check_sample_count(::QuasiMonteCarlo.SamplingAlgorithm, n::Integer) =
    n > 0 || throw(ArgumentError("n must be positive, got $n"))

_check_sample_count(::QuasiMonteCarlo.SobolSample, n::Integer) =
    n > 0 && ispow2(n) ||
    throw(ArgumentError("n must be a positive power of two for SobolSample, got $n"))

function draw(alg::QuasiMonteCarlo.SamplingAlgorithm, pop::Population, n::Integer)
    _check_sample_count(alg, n)
    dists = values(pop.dists)
    dims = map(length, dists)
    U = QuasiMonteCarlo.sample(n, sum(dims), alg)
    offsets = Base.front(cumsum((0, dims...)))
    blocks = map(dists, offsets, dims) do dist, offset, d
        X = unit_transform(dist, view(U, (offset + 1):(offset + d), :))
        size(X) == (d, n) || throw(
            DimensionMismatch("unit_transform for $(typeof(dist)) returned $(size(X)), expected $((d, n))")
        )
        X
    end
    return _columns(pop, blocks)
end

_entry_logpdf(dist::UnivariateDistribution, name::Symbol, columns::NamedTuple) =
    logpdf.(Ref(dist), columns[name])

_entry_logpdf(dist::MultivariateDistribution, name::Symbol, columns::NamedTuple) =
    logpdf(dist, stack((columns[c] for c in _colnames(name, dist)); dims = 1))

"""
    logdensity(pop::Population, columns::NamedTuple) -> Vector

Log density of each sample in `columns`, laid out as [`draw`](@ref) returns them. Columns
that are not in `pop` are ignored; score part of a population with [`subpopulation`](@ref).
"""
function logdensity(pop::Population, columns::NamedTuple)
    absent = setdiff(colnames(pop), keys(columns))
    isempty(absent) || throw(ArgumentError("columns are missing: $(join(absent, ", "))"))
    terms = map(keys(pop.dists), values(pop.dists)) do name, dist
        _entry_logpdf(dist, name, columns)
    end
    return reduce(+, terms)
end

# GWPopulations

Gravitational-wave source populations, quasi-Monte Carlo / i.i.d. sampling, and catalogue I/O. Entry point: `src/GWPopulations.jl`.

- `Population` (`src/population.jl`) is an alias for `Distributions.ProductNamedTupleDistribution`: a product of independent named laws, built with `population(; name = law, ...)` or `product_distribution(nt)`. There is no population supertype or trait; compose with `combine` and `subpopulation`.
- Samples are flat columnar `NamedTuple`s: a univariate entry `k` is column `k`, a `d`-dimensional entry `k` is columns `k_1 … k_d` (`colnames`). `draw(rng | alg, pop, n)` samples, and `logdensity(pop, columns)` scores. These are GWPopulations functions, not `Random.rand` / `logpdf` / `QuasiMonteCarlo.sample` methods: extending those for `ProductNamedTupleDistribution` would be type piracy.
- QMC maps unit-hypercube blocks through `unit_transform(dist, U)` (`src/transforms.jl`), with `U` of size `length(dist) × n`. Extend it for a new joint law.
- `coba(mass)` (`src/coba.jl`) builds the source-frame BNS population; `extrinsic(z)` and `draw_event_pool` (`src/event_pool.jl`) add redshift and isotropic orientation.
- `read_population_file` (`src/io.jl`): CSV and HDF5 catalogue reader.
- `QuasiMonteCarlo` is loaded with `import QuasiMonteCarlo` (never exporting `sample`, to avoid clashing with `Turing.sample`).
- Underlying distribution laws come from `GWDistributions` (GravitationalWaves.jl); do not copy them into this repo. `IsotropicDeclination` is local until it moves upstream.

# GWPopulations

Intrinsic gravitational-wave source populations, quasi-Monte Carlo / i.i.d. sampling, and catalogue I/O. Entry point: `src/GWPopulations.jl`.

- `AbstractPopulation` (`src/population.jl`): subtypes implement `population_components(pop)` and inherit `population_sites`, `Random.rand`, `Distributions.logpdf`, and `QuasiMonteCarlo.sample(n, pop, alg; sites)`. Component QMC transforms dispatch on `transform_component(dist, u)` (built in for univariate laws, `AbstractMvNormal`, `MvLogNormal`, `Product`, and supported `GWDistributions` joint laws; extend for custom joint distributions).
- `COBA` (`src/coba.jl`): source-frame BNS/CBC population subtyping `AbstractPopulation`.
- `read_population_file` (`src/io.jl`): CSV and HDF5 catalogue reader.
- `QuasiMonteCarlo` is loaded with `import QuasiMonteCarlo` (never exporting `sample`, to avoid clashing with `Turing.sample`).
- Underlying distribution laws come from `GWDistributions` (GravitationalWaves.jl); do not copy them into this repo.

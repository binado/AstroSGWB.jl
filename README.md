# GWBackground.jl

[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

Julia workspace for modeling and inferring the **astrophysical stochastic gravitational-wave background** (GWBackground): detector networks and responses, spectral density calculation, and MCMC with Turing / AdvancedHMC.

## Workspace layout

The root repository is organized as a monorepo comprised of different small packages:

| Path | Role |
|------|------|
| [`GWBackground/`](GWBackground/) | Core library: redshift and spectral-density evaluation, detector PSDs/ORFs, reference catalogs and the `CatalogModel` spectrum, Gaussian pair likelihoods, background simulation (re-exports cosmology helpers) |
| [`GWBackgroundInference/`](GWBackgroundInference/) | Inference layer on top of `GWBackground`: Turing model construction, log-posterior helpers, chain I/O |
| [`GWBackgroundImportanceModels/`](GWBackgroundImportanceModels/) | Propagation helpers and the previous BNS Madau–Dickinson importance adapter |
| [GWDistributions](https://github.com/binado/GravitationalWaves.jl/tree/main/packages/GWDistributions) | Population distributions from `packages/GWDistributions` in GravitationalWaves.jl, pinned at the commit that closed [GravitationalWaves.jl#73](https://github.com/binado/GravitationalWaves.jl/issues/73). Not a workspace member. |
| [BackgroundCosmology.jl](https://github.com/binado/BackgroundCosmology.jl) | FLRW cosmology (`FlatLCDM`, `FlatWCDM`, `FlatW0WaCDM`). Not a workspace member; declared as a git source. |
| [`notebooks/`](notebooks/) | **Canonical MCMC workflows** (Pluto / Jupytext): model configuration, NUTS sampling, diagnostics. |
| [`scripts/`](scripts/) | Developer utilities (chain tools, fixture generation, detector noise-curve sync). |


## Installation

Clone the repository and instantiate the workspace from the repo root:

```bash
cd GWBackground.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

That resolves all workspace members, including `GWBackgroundImportanceModels`, and their
shared manifest.

Run tests:

```bash
just test
# or, per package
julia --project=GWBackground -e 'using Pkg; Pkg.test()'
julia --project=GWBackgroundInference -e 'using Pkg; Pkg.test()'
julia --project=GWBackgroundImportanceModels -e 'using Pkg; Pkg.test()'
```

Population distributions come from `packages/GWDistributions` in
[GravitationalWaves.jl](https://github.com/binado/GravitationalWaves.jl). Cosmology is the separate
[BackgroundCosmology.jl](https://github.com/binado/BackgroundCosmology.jl) package (`FlatLCDM`,
`E(c, z)`, `luminosity_distance(c, z)`).

## MCMC inference

### Data and model assembly

1. Build a [`ReferenceCatalog`](GWBackground/src/catalog/reference.jl) of face-on intensities on a linear frequency grid.
2. Wrap it in a `CatalogModel`. `H0` scales the spectrum as `φ⁻¹` and `R₀` as `φ`, with the catalog reference distance held fixed.
3. Score detector pairs with `DiagonalGaussianLikelihood` or `DenseGaussianLikelihood` (`AbstractGaussianLikelihood`). `InspiralBackground` also implements `spectral_density(model, Λ)` and plugs into the same likelihoods.
4. The prior `@model` declares every hyperparameter and returns them as a `NamedTuple`. Fixing one is conditioning, `model | (; R₀ = fiducials.R₀)`.
5. `GWBackgroundInference.gwbackground_turing_model(likelihood, prior)` scores `log_likelihood` in a single forward pass for `CatalogModel` (recording `total_merger_rate` and `importance_relative_ess`).
6. Sample with Turing NUTS and save chains to netCDF via `GWBackgroundInference.rename_posterior_for_netcdf(chain)` + `InferenceObjects.convert_to_inference_data` + `InferenceObjects.to_netcdf`.

The previous importance-sampling contract, `gwbackground_importance_turing_model` and `BNSMadauDickinsonImportanceModel`, is still in the tree.

New waveform catalogs will use `FrequencyDomainWaveforms` from [GravitationalWaves.jl](https://github.com/binado/GravitationalWaves.jl). [scripts/generate_waveforms.py](./scripts/generate_waveforms.py) is a legacy Python accumulator and is not the catalog path.

### Launch Pluto MCMC

From the repository root:

```bash
just pluto
# or
julia --project=notebooks -e 'using Pkg; Pkg.instantiate(); using Pluto; Pluto.run(notebook="notebooks/mcmc.jl")'
```

Edit fiducials, hyperprior bounds, detectors, and sampler settings in the notebook's configuration cell. It builds a 700k-source `COBA` catalog (uniform BNS masses) with `IMRPhenomXAS` waveforms on a 5–200 Hz grid and a constant merger rate `R₀`; swap in a redshift-dependent rate for physical conclusions.

### No headless runner

`notebooks/mcmc.jl` is the only MCMC entry point. It reads no configuration file: detectors, fiducials, hyperprior, `sample_only`, sampler settings, and output paths are all inlined in its configuration cell. There are no config TOMLs or batch scripts Run it in Pluto (`just pluto`).

## Notebooks

Notebooks live under [`notebooks/`](notebooks/) as Pluto (`.jl` with Pluto cell markers) or **Jupytext** “percent” Julia scripts. They activate the `notebooks/` project (`Pkg.activate(@__DIR__)`) and pull in `GWBackground` / `GWBackgroundInference` via path dependencies.

| Notebook | Purpose |
|----------|---------|
| [`notebooks/mcmc.jl`](notebooks/mcmc.jl) | **Canonical** end-to-end `CatalogModel` build (700k-source COBA + IMRPhenomXAS catalog), Ω_GW plot, Turing NUTS, netCDF chain save. |
| [`notebooks/plots.jl`](notebooks/plots.jl) | MCMC diagnostics and figures from saved chains (`FlexiChains`, `PairPlots`, `CairoMakie`). |

### Setup

```bash
julia --project=notebooks -e 'using Pkg; Pkg.instantiate()'
```

For Jupyter, register a kernel (once) from the `notebooks/` directory:

```bash
cd notebooks
julia --project=. -e 'using IJulia; IJulia.installkernel("GWBackground notebooks"; "--project=$(abspath("."))")'
```

Then open the `.jl` files in Jupyter Lab, VS Code, or Cursor with the Julia/IJulia extension (Jupytext notebooks).

To sync paired `.ipynb` files if you use them:

```bash
just sync-notebook
# jupytext 'notebooks/*.ipynb' --to jl:percent
```

Notebook outputs and shared plotting helpers use [`notebooks/src/NotebookSupport.jl`](notebooks/src/NotebookSupport.jl); figures default under `output-test-figures/` unless `GWBackground_FIGURES_DIR` is set.

## Further reading

- [`AGENTS.md`](AGENTS.md) — contributor conventions, testing, and architecture notes.

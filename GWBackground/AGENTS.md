# GWBackground

Kernels below the inference layer: cosmology-agnostic physics, detectors, catalogs, likelihoods. Entry point: `src/GWBackground.jl`.

- Production spectrum: `CatalogModel` over a face-on `ReferenceCatalog` (`src/catalog/reference.jl`), scored on a `DiagonalGaussianLikelihood` or `DenseGaussianLikelihood`.
- `SGWBCatalog` (`src/catalog/catalog.jl`) serves only the previous importance-sampling BNS adapter.
- Detector code: `src/detector/`; definitions and noise curves: `assets/detector/`.
- Cosmology comes from BackgroundCosmology.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo.
- Waveforms for new catalogs come from `FrequencyDomainWaveforms` in GravitationalWaves.jl, not a local generator.
- Detector-accepting functions take `(detectors, frequencies)` in that order. Observation time is `observation_time` in Julian years.

## Testing

- Minimal catalog fixtures are built in memory by `parity_catalog` (`test/parity_test_cache.jl`).
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.

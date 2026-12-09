# GWBackground

Kernels below the inference layer: cosmology-agnostic physics, detectors, catalogs, likelihoods. Entry point: `src/GWBackground.jl`.

- Production spectrum: `CatalogModel` over a face-on `ReferenceCatalog` (`src/catalog/reference.jl`), scored on a `DiagonalGaussianLikelihood` or `DenseGaussianLikelihood`. Its `weighting` is `UniformWeights()` or `Reweighting(log_prob)`.
- Spectral models subtype `AbstractBackgroundModel` and implement `spectral_density(model, Λ)`; `merger_rate(z, Λ)` returns a scalar. `forward(likelihood, Λ)` evaluates a model once into a `ForwardPass`, which `log_likelihood(likelihood, pass)` scores.
- Detector code: `src/detector/`. Geometry is `GWDetectors.Detector` and noise curves are `GWNoise.TabulatedPSD` (GravitationalWaves.jl); a `Network` pairs them under unique names. Use their APIs; do not copy detector tables or noise curves into this repo.
- Cosmology comes from BackgroundCosmology.jl and distributions from GWDistributions (GravitationalWaves.jl); both are declared in `Project.toml`. Use their APIs; do not copy them into this repo.
- Waveforms for new catalogs come from `FrequencyDomainWaveforms` in GravitationalWaves.jl, not a local generator.
- Network-accepting functions take `(network, frequencies)` in that order. Observation time is `observation_time` in Julian years.

## Testing

- Build small catalog fixtures in memory inside the tests.
- Prefer focused numerical tests with explicit tolerances (cosmology, redshift integrals, likelihoods, interpolation).
- Keep type-stable code in likelihood, redshift and spectral-density paths.

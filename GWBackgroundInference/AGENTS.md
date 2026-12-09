# GWBackgroundInference

Sampler boundary: Turing models, `forward_model`, diagnostics, netCDF name mapping. Depends on `GWBackground`; knows nothing about `GWBackgroundImportanceModels` (test-only extra).

- `gwbackground_turing_model` scores a `CatalogModel`; `gwbackground_importance_turing_model` scores the callable `merger_rate_and_log_weights_fn(Λ, samples) -> (rate, log_weights)`.
- `forward_model` (`src/forward.jl`) is the single forward pass, used by the `@model` body and to synthesize `observed` at the fiducials. Score a point with `Turing.logjoint(model, θ)`.
- Hyperparameters `Λ` are a flat `NamedTuple`. Names are declared by a caller-owned prior `@model`, embedded with `to_submodel(prior_model, false)`. Fix a hyperparameter by conditioning at the call site (`model | (; R₀ = fiducials.R₀)`); there are no wrapper helpers.
- Derived quantities are `:=` sites named as in the Python `astrogwb` stack (`total_merger_rate`, `importance_relative_ess`), so netCDFs are diffable.
- Unicode names are kept in Julia; `rename_posterior_for_netcdf` (`ext/`) maps them to ASCII on write via `NETCDF_PARAMETER_NAMES`. FlexiChains/InferenceObjects stay out of the hard deps.
- Save chains with `rename_posterior_for_netcdf(chain)` + `InferenceObjects.convert_to_inference_data` + `InferenceObjects.to_netcdf`.

## Testing

- Generic contract tests live here; physical adapter tests live in `GWBackgroundImportanceModels/test/`.
- Identity tests (`test_catalog_turing.jl`, `test_turing.jl`): `Turing.logjoint` equals log prior plus the Gaussian log likelihood of the same forward pass, with no leftover constant. Scale the noise to the signal, otherwise the test measures floating-point noise.
- Scaling tests: spectrum linear in `R₀` (and `1/H0` for `CatalogModel`).

# GWBackgroundInference

Sampler boundary: Turing models, netCDF name mapping. Depends on `GWBackground`.

- `gwbackground_turing_model` scores a likelihood through `GWBackground.forward`; it uses only `GWBackground` public API. Score a point with `Turing.logjoint(model, θ)`.
- Hyperparameters `Λ` are a flat `NamedTuple`. Names are declared by a caller-owned prior `@model`, embedded with `to_submodel(prior_model, false)`. Fix a hyperparameter by conditioning at the call site (`model | (; R₀ = fiducials.R₀)`); there are no wrapper helpers.
- Derived quantities are `:=` sites named as in the Python `astrogwb` stack (`total_merger_rate`, `importance_relative_ess`), so netCDFs are diffable. A new `ForwardPass.derived` schema needs its own `_derived_sites` method.
- Unicode names are kept in Julia; `rename_posterior_for_netcdf` (`ext/`) maps them to ASCII on write via `NETCDF_PARAMETER_NAMES`. FlexiChains/InferenceObjects stay out of the hard deps.
- Save chains with `rename_posterior_for_netcdf(chain)` + `InferenceObjects.convert_to_inference_data` + `InferenceObjects.to_netcdf`.

## Testing

- Identity tests (`test_catalog_turing.jl`): `Turing.logjoint` equals log prior plus the Gaussian log likelihood of the same forward pass, with no leftover constant. Scale the noise to the signal, otherwise the test measures floating-point noise.
- Scaling tests: spectrum linear in `R₀` (and `1/H0` for `CatalogModel`).

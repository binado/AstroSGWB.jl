# GWBackgroundImportanceModels

Previous contract: BNS Madau–Dickinson importance adapter over an in-memory `SGWBCatalog`. Retained and tested, not the production path.

- A model is a callable `(Λ, samples) -> (rate, log_weights)`: a functor for prepared models (`BNSMadauDickinsonImportanceModel`), a closure for ad-hoc ones.
- Imports nothing from `GWBackgroundInference`; the two meet only at that callable.
- `R₀` (Gpc⁻³ yr⁻¹) is an ordinary hyperparameter read as `Λ.R₀`.

## Testing

Adapter parity, cache, AD and concrete Turing integration tests belong in `test/`, including the identity test against the real BNS adapter for both inclination modes.

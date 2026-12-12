# GWBackgroundInference

```@meta
CurrentModule = GWBackgroundInference
```

An observation stores the detector response and noise independently of the source
model and measured data. For a catalog with isotropically oriented quadrupoles,

```julia
using GWBackgroundInference, Distributions

obs = DenseObservation(network, frequencies, sky; observation_time = 1.0)
m = background_moments(model, Λ, obs)
Σ = covariance_components(obs, m)
d = distribution(obs, m)
data = rand(rng, d)
score = logpdf(d, data)
```

The vector contains all frequencies for the first detector pair, then all
frequencies for the next pair. Convert an existing `[pair, frequency]` matrix
with `vec(permutedims(Y))`.

`Σ.count + Σ.intensity` recovers the full Stokes-I covariance.
`Σ.linear + Σ.circular` isolates polarization. The distribution uses a precomputed
sum of overlaps so constructing it does not allocate the separate matrices.

For detector noise alone, use `DiagonalObservation(network, frequencies; observation_time = 1.0)`.
Passing this observation to `background_moments` skips the catalog second moment.
The two-argument call `background_moments(model, Λ)` returns all available moments.

```@autodocs
Modules = [GWBackgroundInference]
```

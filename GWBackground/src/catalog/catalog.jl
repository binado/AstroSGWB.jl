"""
    SGWBCatalog{S<:NamedTuple}

Waveform catalog reduced for SGWB inference: the shared frequency axis, per-sample
per-frequency polarization power `|h₊|² + |h×|²`, and the per-sample source parameters
that produced it.

`polarization_power` starts out referenced to the **electromagnetic** luminosity distance, i.e.
before the fiducial `(D_L/D_gw)²` scaling. Callers re-reference it to the fiducial GW
distance with `GWBackgroundImportanceModels.apply_gw_distance_correction!` before preparing an
importance model; after an in-place call the field is no longer EM-referenced, and because the
correction is not idempotent a second call on the same object squares the factor. Use
the out-of-place `GWBackgroundImportanceModels.apply_gw_distance_correction` where a cell or
block may re-run.

`samples` is a NamedTuple whose keys are the source-parameter column names (e.g.
`:mass_1_source`, `:redshift`, `:inclination`, ...). `polarization_power` has shape
`(nfreq, nsamples)`, column-major friendly for the importance-sampling hot loop.

Band selection is the caller's job: slice `frequencies` and the rows of
`polarization_power` before calling an inference model. This struct is in-memory.
There is no `waveform_catalog` v1 reader.
"""
struct SGWBCatalog{S <: NamedTuple}
    frequencies::Vector{Float64}
    polarization_power::Matrix{Float64}
    samples::S
    approximant::String

    function SGWBCatalog{S}(
            frequencies, polarization_power, samples::S,
            approximant
        ) where {S <: NamedTuple}
        size(polarization_power, 1) == length(frequencies) || throw(
            DimensionMismatch(
                "polarization_power has $(size(polarization_power, 1)) rows for " *
                    "$(length(frequencies)) frequencies"
            )
        )
        all(isfinite, frequencies) && all(>=(0), frequencies) &&
            issorted(frequencies; lt = <=) || throw(
            ArgumentError(
                "frequencies must be finite, non-negative and strictly increasing"
            )
        )
        all(isfinite, polarization_power) || throw(
            ArgumentError(
                "polarization_power contains non-finite entries"
            )
        )
        for (name, column) in pairs(samples)
            length(column) == size(polarization_power, 2) || throw(
                DimensionMismatch(
                    "sample column $name has $(length(column)) entries for " *
                        "$(size(polarization_power, 2)) waveforms"
                )
            )
        end
        return new{S}(frequencies, polarization_power, samples, approximant)
    end
end

function SGWBCatalog(
        frequencies, polarization_power, samples::S,
        approximant
    ) where {S <: NamedTuple}
    return SGWBCatalog{S}(frequencies, polarization_power, samples, approximant)
end

nsamples(c::SGWBCatalog) = size(c.polarization_power, 2)
nfreq(c::SGWBCatalog) = size(c.polarization_power, 1)

"""
    average_mode(catalog::SGWBCatalog) -> AbstractAverageMode

Derive the inclination-averaging convention from the catalog's own `inclination`
column: an all-zero column means the waveforms were generated face-on and the
`2/5` inclination average must still be applied analytically
([`AnalyticInclination`](@ref)); any non-zero entry means the Monte Carlo average
over catalog samples already performs it ([`CatalogInclination`](@ref)).

A catalog with no `inclination` column falls back to [`AnalyticInclination`](@ref) and
logs a warning, because a mislabeled convention biases the fit by a constant factor with no
other symptom. A non-finite inclination throws.

Pass `average_mode` explicitly to [`spectral_density`](@ref),
`GWBackgroundInference.forward_model`, and
`GWBackgroundInference.gwbackground_importance_turing_model` to override the derived value.
"""
function average_mode(catalog::SGWBCatalog)
    if !haskey(catalog.samples, :inclination)
        @warn "catalog has no `inclination` column; assuming face-on waveforms (AnalyticInclination)" maxlog = 1
        return AnalyticInclination()
    end
    all(isfinite, catalog.samples.inclination) || throw(
        ArgumentError(
            "catalog inclination column contains non-finite entries"
        )
    )
    return all(iszero, catalog.samples.inclination) ? AnalyticInclination() :
        CatalogInclination()
end

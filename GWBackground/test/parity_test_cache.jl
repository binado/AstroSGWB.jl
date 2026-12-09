# Test-only synthetic catalog fixtures. Include after `using GWBackground` (see `runtests.jl`).

const _PARITY_APPROXIMANT = "IMRPhenomPV2_NRTidalv2"

# The DC bin (f = 0) is out of band; callers slice it off (see `parity_problem_context`).
const _PARITY_FREQUENCIES = [0.0, 20.0, 40.0]

function _parity_hyperparameters(overrides::NamedTuple = NamedTuple())
    defaults = (H0 = 67.0, Ωm = 0.315, Ξ₀ = 1.0, Ξₙ = 0.0, γ = 2.7, κ = 3.0, zpeak = 2.5)
    values = merge(defaults, overrides)
    return (; (name => Float64(values[name]) for name in keys(defaults))...)
end

function _parity_hyperparameters_w0(overrides::NamedTuple = NamedTuple())
    defaults = (
        H0 = 67.0, Ωm = 0.315, w0 = -0.9, Ξ₀ = 1.0, Ξₙ = 0.0,
        γ = 2.7, κ = 3.0, zpeak = 2.5,
    )
    values = merge(defaults, overrides)
    return (; (name => Float64(values[name]) for name in keys(defaults))...)
end

function _make_bns_samples(
        masses1, masses2, redshifts; chi1 = nothing, chi2 = nothing,
        lambda1 = nothing, lambda2 = nothing, luminosity_distances = nothing
    )
    n = length(redshifts)
    chi1 = isnothing(chi1) ? fill(0.0, n) : chi1
    chi2 = isnothing(chi2) ? fill(0.0, n) : chi2
    lambda1 = isnothing(lambda1) ? fill(100.0, n) : lambda1
    lambda2 = isnothing(lambda2) ? fill(100.0, n) : lambda2
    luminosity_distances = isnothing(luminosity_distances) ?
        fill(500.0, n) : luminosity_distances
    return (
        mass_1_source = collect(Float64, masses1),
        mass_2_source = collect(Float64, masses2),
        redshift = collect(Float64, redshifts),
        chi_1 = collect(Float64, chi1),
        chi_2 = collect(Float64, chi2),
        lambda_1 = collect(Float64, lambda1),
        lambda_2 = collect(Float64, lambda2),
        luminosity_distance = collect(Float64, luminosity_distances),
    )
end

function _sgwb_catalog(
        samples::NamedTuple, polarization_power::AbstractMatrix{<:Real};
        inclination = nothing
    )
    n = size(polarization_power, 2)
    incl = isnothing(inclination) ? zeros(n) : collect(Float64, inclination)
    return SGWBCatalog(
        collect(Float64, _PARITY_FREQUENCIES),
        collect(Float64, polarization_power),
        merge(samples, (inclination = incl,)),
        _PARITY_APPROXIMANT
    )
end

function _build_parity_catalog(variant::Symbol)
    if variant == :posterior
        samples = _make_bns_samples(
            [1.4, 1.4], [1.2, 1.2], [0.1, 0.2];
            luminosity_distances = [430.0, 880.0]
        )
        power = Float64[0.0 0.0; 1.0 4.0; 2.0 5.0]
        return _sgwb_catalog(samples, power)
    elseif variant == :full_intrinsic
        samples = _make_bns_samples(
            [1.8, 2.2, 1.4, 2.4], [1.2, 1.7, 1.1, 1.3], [0.1, 0.2, 0.3, 0.5];
            chi1 = [0.0, 0.2, -0.1, 0.5],
            chi2 = [0.1, -0.2, 0.0, 0.3],
            lambda1 = [400.0, 800.0, 1200.0, 2000.0],
            lambda2 = [300.0, 600.0, 700.0, 1500.0],
            luminosity_distances = [430.0, 880.0, 1350.0, 2300.0]
        )
        power = Float64[
            0.0 0.0 0.0 0.0
            1.0 1.5 2.0 2.5
            2.0 2.5 3.0 3.5
        ]
        return _sgwb_catalog(samples, power)
    elseif variant == :importance_context || variant == :posterior_v2_minimal
        samples = _make_bns_samples(
            [1.4, 1.4], [1.2, 1.2], [0.1, 0.2];
            luminosity_distances = [430.0, 880.0]
        )
        power = Float64[0.0 0.0; 1.0 1.5; 2.0 2.5]
        return _sgwb_catalog(samples, power)
    elseif variant == :sampled_inclination
        samples = _make_bns_samples(
            [1.4, 1.4], [1.2, 1.2], [0.1, 0.2];
            luminosity_distances = [430.0, 880.0]
        )
        power = Float64[0.0 0.0; 1.0 1.5; 2.0 2.5]
        return _sgwb_catalog(samples, power; inclination = [0.0, 0.7])
    elseif variant == :w0cdm
        samples = _make_bns_samples(
            [1.4, 1.4], [1.2, 1.2], [0.1, 0.2];
            luminosity_distances = [430.0, 880.0]
        )
        power = Float64[0.0 0.0; 1.0 1.5; 2.0 2.5]
        return _sgwb_catalog(samples, power)
    else
        throw(ArgumentError("unknown parity catalog variant $(repr(variant))"))
    end
end

const _PARITY_CATALOGS = Dict{Symbol, SGWBCatalog}()

# The local merger rate used to travel with this: S7 made it the live `Λ.R₀`, which
# belongs to the importance model's hyperparameters, not to detector state.
function parity_observation_kwargs(variant::Symbol)
    if variant == :posterior || variant == :full_intrinsic
        return (observation_time = 1.0e-6,)
    else
        return (observation_time = 1.0,)
    end
end

"""
    parity_bns_samples_from_catalog(catalog_samples) -> NamedTuple

Test-side mirror of the caller's slim BNS sample restructuring: keep only the `redshift`
and `luminosity_distance` columns the importance-weight loop reads.
"""
function parity_bns_samples_from_catalog(catalog_samples::NamedTuple)
    return (
        redshift = copy(catalog_samples.redshift),
        luminosity_distance = copy(catalog_samples.luminosity_distance),
    )
end

"""
    parity_catalog(variant) -> SGWBCatalog

In-memory fixture for `variant`. Generated once and cached. The cached polarization
power stays referenced to the electromagnetic luminosity distance; callers that apply
the GW-distance correction copy the matrix first.

Variants: `:posterior`, `:full_intrinsic`, `:importance_context`,
`:posterior_v2_minimal` (alias for `:importance_context`), `:sampled_inclination`,
`:w0cdm`.
"""
function parity_catalog(variant::Symbol)
    return get(_PARITY_CATALOGS, variant) do
        catalog = _build_parity_catalog(variant)
        _PARITY_CATALOGS[variant] = catalog
        return catalog
    end
end

"""
    parity_problem_context(variant, detectors)
        -> (; polarization_power, samples, fiducials, frequencies, effective_psd,
              observation_time, average_mode)

Load the parity catalog for `variant`, restructure its samples, and compute the
detector network's banded [`effective_psd`](@ref). Physical importance-model
preparation is tested by `GWBackgroundImportanceModels`; this core fixture only owns
catalog, sample, and observation data.
"""
function parity_problem_context(variant::Symbol, detectors)
    catalog = parity_catalog(variant)
    P = ModifiedPropagation
    Λ = variant == :w0cdm ?
        _parity_hyperparameters_w0((γ = 2.7, κ = 3.0, zpeak = 2.5)) :
        if variant == :posterior || variant == :full_intrinsic
            _parity_hyperparameters((γ = 2.7, κ = 3.0, zpeak = 2.0))
    else
            _parity_hyperparameters((γ = 2.7, κ = 3.0, zpeak = 2.5))
    end
    samples = parity_bns_samples_from_catalog(catalog.samples)
    # Re-reference the stored EM-distance polarization power to the fiducial GW distance, matching the
    # `+2 log Ξ_fid` term the importance model's log-weights carry. Every parity variant
    # uses Ξ₀ = 1, so this is currently a no-op. Copy the matrix so the cache stays EM-referenced.
    power = copy(catalog.polarization_power)
    working = SGWBCatalog(
        copy(catalog.frequencies), power, catalog.samples, catalog.approximant
    )
    apply_gw_distance_correction!(working, propagation(P, Λ))
    kw = parity_observation_kwargs(variant)
    # Band selection is the caller's job: keep every bin above DC.
    band = working.frequencies .> 0.0
    polarization_power = working.polarization_power[band, :]
    frequencies = working.frequencies[band]
    eff_psd = effective_psd(Vector{Detector}(collect(detectors)), frequencies)
    return (;
        polarization_power = polarization_power,
        samples = samples,
        fiducials = Λ,
        frequencies = frequencies,
        effective_psd = eff_psd,
        observation_time = kw.observation_time,
        average_mode = average_mode(catalog),
    )
end

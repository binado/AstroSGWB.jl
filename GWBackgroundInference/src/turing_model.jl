using Distributions: MvNormal
using LinearAlgebra: Diagonal
using Turing

"""
    gwbackground_importance_turing_model(merger_rate_and_log_weights_fn, polarization_power,
                                      samples, prior_model, observed, frequencies, effective_psd,
                                      observation_time, average_mode) -> DynamicPPL.Model

The Turing model scoring `merger_rate_and_log_weights_fn(Λ, samples) -> (rate, log_weights)`
against `observed` (see the `GWBackgroundInference` module docstring for the model contract).
There is no convenience constructor: callers with no external spectrum to fit synthesize
`observed` at the fiducial point themselves,
`forward_model(merger_rate_and_log_weights_fn, polarization_power, samples, fiducials; average_mode).spectral_density`.

**One `average_mode` must reach both sides.** The same value builds the data and scores
it; splitting them makes the synthesized `observed` and the model disagree by a constant
factor with no other symptom.

Every frequency bin is scored: `polarization_power`, `observed`, `frequencies`, and `effective_psd`
must already be restricted to the analysis band (slice them with one mask beforehand).
`effective_psd` is the network effective strain PSD from [`GWBackground.effective_psd`](@ref)
and `observation_time` the duration in years (Julian year); the per-bin Gaussian scale is
derived in the model body via [`GWBackground.gaussian_bin_scale`](@ref) from `effective_psd`,
`frequencies`, and `observation_time`.

`prior_model` is a caller-owned Turing `@model` whose `~` sites declare every hyperparameter
`merger_rate_and_log_weights_fn` reads (sampled or not). It is embedded with
`to_submodel(prior_model, false)` so conditioning and scoring use bare symbols. Fixing a
hyperparameter is Turing conditioning at the call site, `model | (; R₀ = fiducials.R₀)`:
the pinned value enters as an observation, its prior density folds into the joint as a
sampling-irrelevant constant, and the chain contains exactly the unconditioned variables
**by construction** -- no helpers, no subset validation. A pinned value outside its prior
support scores `-Inf` at the first evaluation, so a misconfigured pin fails loudly before
the sampler burns wall clock. A name the callable needs but `prior_model` omits surfaces as a
`KeyError` on `Λ.name` at the same point.

Two derived quantities are recorded on every saved draw as `:=` sites, so they reach the
chain (and the netCDF `posterior` group) rather than being computed and thrown away:
`total_merger_rate` and `importance_relative_ess`. The names and definitions match the
Python `astrogwb` stack's `spectral_density_model`, so the two projects' netCDFs are
directly comparable. `:=` is free here: its right-hand side is evaluated unconditionally
either way, and Turing already re-evaluates the model once per saved draw to collect the
log probabilities in `sample_stats`.

`average_mode` is positional rather than a keyword: the positional path through DynamicPPL
is what the tests exercise, and positional arguments stay visible in `model.args` when
introspecting a built model. Singleton instances (not `Type`s) pass through
`transform_args` untouched.
"""
@model function gwbackground_importance_turing_model(
        merger_rate_and_log_weights_fn,
        polarization_power::AbstractMatrix{<:Real},
        samples::NamedTuple,
        prior_model,
        observed::AbstractVector{<:Real},
        frequencies::AbstractVector{<:Real},
        effective_psd::AbstractVector{<:Real},
        observation_time::Real,
        average_mode::AbstractAverageMode
    )
    # `false`: no varname prefixing, so caller-side conditioning (`model | (; R₀ = …)`)
    # and scoring (`Turing.logjoint(model, θ)`) address the prior model's variables by the
    # same bare symbols the caller already uses.
    Λ ~ to_submodel(prior_model, false)
    forward = forward_model(
        merger_rate_and_log_weights_fn, polarization_power, samples,
        Λ; average_mode
    )
    Sh = forward.spectral_density

    # O(nfreq) elementwise work -- noise next to the weight contraction.
    scale = gaussian_bin_scale(;
        effective_psd = effective_psd,
        frequencies = frequencies,
        observation_time = observation_time
    )

    total_merger_rate := forward.rate
    importance_relative_ess := normalized_ess(forward.weights; strict = false)

    observed ~ MvNormal(
        Sh,
        Diagonal(scale .^ 2)
    )
    return nothing
end

function _score_catalog_likelihood(
        likelihood::GWBackground.DiagonalGaussianLikelihood,
        forward
    )
    return GWBackground._diagonal_log_likelihood_from_spectrum(
        likelihood, forward.spectral_density
    )
end

function _score_catalog_likelihood(
        likelihood::GWBackground.DenseGaussianLikelihood,
        forward
    )
    return GWBackground._dense_log_likelihood_from_moments(
        likelihood, forward.spectral_density, forward.intensity_second_moment
    )
end

"""
    gwbackground_turing_model(likelihood::GWBackground.AbstractGaussianLikelihood, prior_model)

Scores [`log_likelihood`](@ref) of a diagonal or dense pair-spectrum likelihood. `prior_model`
declares every hyperparameter the spectral model reads. Conditioning still fixes one:
`model | (; R₀ = fiducials.R₀)`. When `likelihood.model` is a [`CatalogModel`](@ref),
the forward pass runs once and records `total_merger_rate` and `importance_relative_ess` as
`:=` sites.
"""
@model function gwbackground_turing_model(
        likelihood::GWBackground.AbstractGaussianLikelihood,
        prior_model
    )
    Λ ~ to_submodel(prior_model, false)
    if likelihood.model isa GWBackground.CatalogModel
        # `strict = false`: a NaN/`+Inf` importance weight at a wild NUTS proposal must
        # reject that point (non-finite score -> `-Inf` below), not abort the chain.
        forward = GWBackground._catalog_forward(
            likelihood.model, Λ;
            need_second_moment = Val(likelihood isa GWBackground.DenseGaussianLikelihood),
            strict = false
        )
        total_merger_rate := forward.total_merger_rate
        importance_relative_ess := forward.importance_relative_ess
        score = _score_catalog_likelihood(likelihood, forward)
        Turing.@addlogprob! isnan(score) ? oftype(score, -Inf) : score
    else
        Turing.@addlogprob! GWBackground.log_likelihood(likelihood, Λ)
    end
    return nothing
end

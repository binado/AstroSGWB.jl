using Turing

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

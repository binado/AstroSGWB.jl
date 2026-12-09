using Turing

# `:=` sites need literal names, so each derived-quantity schema a model can return gets its
# own submodel method. Names match the Python `astrogwb` stack.
@model function _derived_sites(
        derived::NamedTuple{(:total_merger_rate, :importance_relative_ess)}
    )
    total_merger_rate := derived.total_merger_rate
    importance_relative_ess := derived.importance_relative_ess
    return nothing
end

@model function _derived_sites(derived::NamedTuple{()})
    return nothing
end

"""
    gwbackground_turing_model(likelihood::GWBackground.AbstractGaussianLikelihood, prior_model)

Scores [`log_likelihood`](@ref) of a diagonal or dense pair-spectrum likelihood. `prior_model`
declares every hyperparameter the spectral model reads. Conditioning still fixes one:
`model | (; R₀ = fiducials.R₀)`. The model is evaluated once per point through
`GWBackground.forward`, and its derived quantities (for a [`CatalogModel`](@ref),
`total_merger_rate` and `importance_relative_ess`) are recorded as `:=` sites.
"""
@model function gwbackground_turing_model(
        likelihood::GWBackground.AbstractGaussianLikelihood,
        prior_model
    )
    Λ ~ to_submodel(prior_model, false)
    # `strict = false`: a NaN/`+Inf` importance weight at a wild NUTS proposal must reject
    # that point (non-finite score -> `-Inf` below), not abort the chain.
    pass = GWBackground.forward(likelihood, Λ; strict = false)
    derived_return ~ to_submodel(_derived_sites(pass.derived), false)
    score = GWBackground.log_likelihood(likelihood, pass)
    Turing.@addlogprob! isnan(score) ? oftype(score, -Inf) : score
    return nothing
end

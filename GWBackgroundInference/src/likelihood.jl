# Gaussian likelihoods of detector-pair cross powers.
# Observation time is in years at this boundary.

"""
Abstract supertype for Gaussian pair cross-power likelihoods. A subtype stores its
background model and pair data, exposed through `_model` and `_layout`.
"""
abstract type AbstractGaussianLikelihood end

"""Pair cross powers `Y[pair, frequency]` and the normalized overlaps that predict them."""
struct _PairLayout
    overlap::Matrix{Float64}
    sigma::Matrix{Float64}
    variance::Matrix{Float64}
    inv_variance::Matrix{Float64}
    log_norm::Float64
    observed::Matrix{Float64}
    frequencies::Vector{Float64}
    observation_time::Float64
end

function _pair_layout(network::Network, frequencies, observed, observation_time)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("likelihood requires at least two detectors"))
    frequencies = Float64.(collect(frequencies))
    npair = length(pair_list)
    nfreq = length(frequencies)
    size(observed) == (npair, nfreq) ||
        throw(DimensionMismatch("observed must have shape (npair, nfreq)"))
    overlap = Matrix{Float64}(undef, npair, nfreq)
    for (index, (first, second)) in enumerate(pair_list)
        overlap[index, :] = overlap_reduction_function(
            network[first].detector, network[second].detector, frequencies
        )
    end
    sigma = pair_cross_power_std(network, frequencies; observation_time)
    all(isfinite, sigma) && all(>(0), sigma) || throw(
        ArgumentError(
            "pair noise standard deviations must be finite and positive; check the detector " *
                "PSDs over the frequency grid"
        )
    )
    all(isfinite, observed) ||
        throw(ArgumentError("observed cross powers must be finite"))
    variance = sigma .^ 2
    inv_variance = inv.(variance)
    log_norm = -0.5 * (sum(log, variance) + length(variance) * log(2π))
    return _PairLayout(
        overlap, sigma, variance, inv_variance, log_norm,
        Float64.(observed), frequencies, Float64(observation_time)
    )
end

function _mean_cross_power(layout::_PairLayout, spectral_density::AbstractVector{<:Real})
    length(spectral_density) == length(layout.frequencies) ||
        throw(DimensionMismatch("spectral density must match the frequency grid"))
    return layout.overlap .* transpose(spectral_density)
end

function _flatten(matrix::AbstractMatrix)
    return [matrix[pair, bin] for pair in axes(matrix, 1) for bin in axes(matrix, 2)]
end

"""
    DiagonalGaussianLikelihood(model, network, frequencies, observed; observation_time)

Gaussian likelihood of pair cross powers with detector noise only. `observed`
has shape `(npair, nfreq)` in [`detector_pairs`](@ref) order. `observation_time` is in years.
"""
struct DiagonalGaussianLikelihood{M <: AbstractBackgroundModel} <: AbstractGaussianLikelihood
    model::M
    layout::_PairLayout
end

function DiagonalGaussianLikelihood(
        model::AbstractBackgroundModel,
        network::Network,
        frequencies,
        observed;
        observation_time::Real
    )
    return DiagonalGaussianLikelihood(
        model, _pair_layout(network, frequencies, observed, observation_time)
    )
end

"""
    DenseGaussianLikelihood(model, network, frequencies, observed, sky; observation_time)

Gaussian pair cross powers with detector and finite-catalog noise. The catalog's
intensity second moment multiplies the connected overlap
`Γᴵᴵ + (Γᵠᵠ + Γᵁᵁ)/71 + (69/71)Γⱽⱽ` of isotropically oriented quadrupoles.
`observation_time` is in years. See [`covariance_components`](@ref) for the decomposition.
"""
struct DenseGaussianLikelihood{M <: CatalogModel} <: AbstractGaussianLikelihood
    model::M
    layout::_PairLayout
    overlaps::@NamedTuple{
        connected::Array{Float64, 4}, intensity::Array{Float64, 4},
        linear::Array{Float64, 4}, circular::Array{Float64, 4},
    }
    function DenseGaussianLikelihood(
            model::M, network::Network, frequencies, observed, sky::SkySample;
            observation_time::Real
        ) where {M <: CatalogModel}
        layout = _pair_layout(network, frequencies, observed, observation_time)
        stokes = stokes_overlap_reduction_functions(network, layout.frequencies, sky)
        # Reuse the four sky integrals for the three physical terms and their sum.
        # The sum is independent of the population and is all the score needs.
        intensity, linear, connected, circular = stokes.II, stokes.QQ, stokes.UU, stokes.VV
        @. linear = (linear + connected) / 71
        @. circular *= 69 / 71
        @. connected = intensity + linear + circular
        return new{M}(model, layout, (; connected, intensity, linear, circular))
    end
end

_model(likelihood::Union{DiagonalGaussianLikelihood, DenseGaussianLikelihood}) =
    likelihood.model
_layout(likelihood::Union{DiagonalGaussianLikelihood, DenseGaussianLikelihood}) =
    likelihood.layout

"""Expected pair cross powers `γ_ab(f) S_h(f)`, shape `(npair, nfreq)`."""
function mean_cross_power(likelihood::AbstractGaussianLikelihood, Λ::NamedTuple)
    return _mean_cross_power(_layout(likelihood), spectral_density(_model(likelihood), Λ))
end

"""
    forward(likelihood, Λ; strict = true) -> ForwardPass

Evaluate the likelihood's model at `Λ`, computing exactly what this likelihood scores (the
intensity second moment only for a dense likelihood) plus the model's derived quantities.
`strict = false` lets NaN or `+Inf` importance weights propagate into the score instead of
throwing, so a sampler can reject the point. Score the result with
[`log_likelihood`](@ref)`(likelihood, pass)`.
"""
function GWBackground.forward(
        likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple; strict::Bool = true
    )
    return forward(likelihood.model, Λ, Val(false); strict)
end
function GWBackground.forward(
        likelihood::DenseGaussianLikelihood, Λ::NamedTuple; strict::Bool = true
    )
    return forward(likelihood.model, Λ, Val(true); strict)
end

"""Covariance of the flattened pair data. The diagonal likelihood ignores `Λ`."""
function covariance(likelihood::DiagonalGaussianLikelihood, ::NamedTuple)
    return Diagonal(_flatten(likelihood.layout.variance))
end

function _catalog_covariance(
        likelihood::DenseGaussianLikelihood, moment::AbstractMatrix{<:Real}, overlap
    )
    layout = likelihood.layout
    scale = NORMALIZED_ORF_SCALE^2 / year_to_second(layout.observation_time)
    npair, nfreq = size(layout.observed)
    size(moment) == (nfreq, nfreq) ||
        throw(DimensionMismatch("intensity second moment must match the frequency grid"))
    T = promote_type(Float64, eltype(moment))
    cov = Matrix{T}(undef, npair * nfreq, npair * nfreq)
    @inbounds for other in 1:npair, other_bin in 1:nfreq, pair in 1:npair, bin in 1:nfreq
        column = (other - 1) * nfreq + other_bin
        row = (pair - 1) * nfreq + bin
        cov[row, column] = scale * overlap[pair, bin, other, other_bin] * moment[bin, other_bin]
    end
    return cov
end

function _dense_covariance_from_moment(likelihood::DenseGaussianLikelihood, moment)
    cov = _catalog_covariance(likelihood, moment, likelihood.overlaps.connected)
    variance = likelihood.layout.variance
    nfreq = size(variance, 2)
    for pair in axes(variance, 1), bin in axes(variance, 2)
        row = (pair - 1) * nfreq + bin
        cov[row, row] += variance[pair, bin]
    end
    return cov
end

function covariance(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    return _dense_covariance_from_moment(likelihood, intensity_second_moment(likelihood.model, Λ))
end

"""
    covariance_components(likelihood::DenseGaussianLikelihood, Λ)
    covariance_components(likelihood::DenseGaussianLikelihood, pass::ForwardPass)

Covariance matrices in pair-major, frequency-minor order. The five terms
`(; detector, count, intensity, linear, circular)` sum to [`covariance`](@ref).
The count term is `μ μᵀ / (ℛ T)` for the mean pair signal `μ` and expected event
count `ℛ T`. The intensity term is the Stokes-I covariance after subtracting count.
"""
function covariance_components(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    return covariance_components(likelihood, forward(likelihood, Λ))
end

function covariance_components(
        likelihood::DenseGaussianLikelihood, pass::ForwardPass{<:Any, <:AbstractMatrix}
    )
    layout = likelihood.layout
    overlaps = likelihood.overlaps
    mean = _flatten(_mean_cross_power(layout, pass.spectral_density))
    expected_count = pass.derived.total_merger_rate * year_to_second(layout.observation_time)
    count = mean * transpose(mean)
    iszero(expected_count) || (count ./= expected_count)
    term(overlap) = _catalog_covariance(likelihood, pass.intensity_second_moment, overlap)
    intensity = term(overlaps.intensity)
    intensity .-= count
    return (;
        detector = Diagonal(_flatten(layout.variance)), count, intensity,
        linear = term(overlaps.linear), circular = term(overlaps.circular),
    )
end

function _log_density!(mean::AbstractVector, observed::AbstractVector, cov::AbstractMatrix)
    residual = observed .- mean
    factor = cholesky!(Symmetric(cov); check = false)
    # A covariance that is not positive definite is a point the sampler should reject,
    # not an exception that aborts the chain.
    issuccess(factor) || return oftype(float(sum(residual)), -Inf)
    whitened = factor.L \ residual
    log_det = 2 * sum(log, diag(factor.L))
    return -0.5 * (sum(abs2, whitened) + log_det + length(mean) * log(2π))
end

function _diagonal_log_likelihood_from_mean(
        mean::AbstractMatrix,
        observed::AbstractMatrix,
        inv_variance::AbstractMatrix{Float64},
        log_norm::Float64
    )
    T = promote_type(eltype(mean), eltype(observed), Float64)
    chi2 = zero(T)
    @inbounds for index in eachindex(mean, observed, inv_variance)
        chi2 += abs2(observed[index] - mean[index]) * inv_variance[index]
    end
    return log_norm - 0.5 * chi2
end

function _diagonal_log_likelihood(
        likelihood::DiagonalGaussianLikelihood,
        spectral_density::AbstractVector{<:Real}
    )
    layout = likelihood.layout
    mean = _mean_cross_power(layout, spectral_density)
    return _diagonal_log_likelihood_from_mean(
        mean, layout.observed, layout.inv_variance, layout.log_norm
    )
end

function _dense_log_likelihood(
        likelihood::DenseGaussianLikelihood,
        spectral_density::AbstractVector{<:Real},
        moment::AbstractMatrix{<:Real}
    )
    mean = _flatten(_mean_cross_power(likelihood.layout, spectral_density))
    observed = _flatten(likelihood.layout.observed)
    cov = _dense_covariance_from_moment(likelihood, moment)
    return _log_density!(mean, observed, cov)
end

"""
    log_likelihood(likelihood, Λ::NamedTuple)
    log_likelihood(likelihood, pass::ForwardPass)

Gaussian log likelihood of the stored pair data, at a hyperparameter point or for a
[`forward`](@ref) pass already evaluated on this likelihood.
"""
function log_likelihood(likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple)
    return _diagonal_log_likelihood(likelihood, spectral_density(likelihood.model, Λ))
end

function log_likelihood(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    return log_likelihood(likelihood, forward(likelihood, Λ))
end

function log_likelihood(likelihood::DiagonalGaussianLikelihood, pass::ForwardPass)
    return _diagonal_log_likelihood(likelihood, pass.spectral_density)
end

function log_likelihood(
        likelihood::DenseGaussianLikelihood, pass::ForwardPass{<:Any, <:AbstractMatrix}
    )
    return _dense_log_likelihood(
        likelihood, pass.spectral_density, pass.intensity_second_moment
    )
end

"""
    amplitude_weights(likelihood::DiagonalGaussianLikelihood, Λ)

Weights of the inverse-variance unbiased estimator of an overall amplitude multiplying
the mean spectrum. A standalone diagnostic: the Turing models do not use it. Defined only
for the diagonal likelihood, because a dense covariance built from the second moment does
not scale with that amplitude in the same way.
"""
function amplitude_weights(likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple)
    mean = _flatten(mean_cross_power(likelihood, Λ))
    variance = _flatten(likelihood.layout.variance)
    projected = mean ./ variance
    return projected ./ dot(projected, mean)
end

function amplitude_weights(::DenseGaussianLikelihood, ::NamedTuple)
    throw(
        ArgumentError(
            "amplitude weights are only defined for DiagonalGaussianLikelihood"
        )
    )
end

"""`w · observed` for one flattened realization."""
function amplitude_estimate(weights::AbstractVector{<:Real}, observed::AbstractVector{<:Real})
    return dot(weights, observed)
end

"""`wᵀ Σ w`."""
function amplitude_variance(weights::AbstractVector{<:Real}, covariance::AbstractMatrix{<:Real})
    return dot(weights, covariance * weights)
end

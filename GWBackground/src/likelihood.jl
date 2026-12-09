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
    sigma = Matrix{Float64}(undef, npair, nfreq)
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = network[first]
        detector_2 = network[second]
        overlap[index, :] = overlap_reduction_function(detector_1.detector, detector_2.detector, frequencies)
        sigma[index, :] = pair_cross_power_std(
            psd.(frequencies, detector_1.psd; outside = :inf), psd.(frequencies, detector_2.psd; outside = :inf), frequencies;
            observation_time
        )
    end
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

The diagonal likelihood plus the intensity second moment contracted with the
generalized overlap of `sky`. Only a [`CatalogModel`](@ref) has an intensity second moment.
"""
struct DenseGaussianLikelihood{M <: CatalogModel} <: AbstractGaussianLikelihood
    model::M
    layout::_PairLayout
    generalized_overlap::Array{Float64, 4}
    function DenseGaussianLikelihood(
            model::M, layout::_PairLayout, generalized_overlap::Array{Float64, 4}
        ) where {M <: CatalogModel}
        npair, nfreq = size(layout.observed)
        size(generalized_overlap) == (npair, nfreq, npair, nfreq) ||
            throw(
            DimensionMismatch(
                "generalized_overlap has size $(size(generalized_overlap)); expected " *
                    "$((npair, nfreq, npair, nfreq)) to match the observed pair spectra"
            )
        )
        return new{M}(model, layout, generalized_overlap)
    end
end

function DenseGaussianLikelihood(
        model::CatalogModel,
        network::Network,
        frequencies,
        observed,
        sky::SkySample;
        observation_time::Real
    )
    layout = _pair_layout(network, frequencies, observed, observation_time)
    overlap = generalized_overlap_reduction_function(network, frequencies, sky)
    return DenseGaussianLikelihood(model, layout, overlap)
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
function forward(likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple; strict::Bool = true)
    return _forward(likelihood.model, Λ, Val(false); strict)
end
function forward(likelihood::DenseGaussianLikelihood, Λ::NamedTuple; strict::Bool = true)
    return _forward(likelihood.model, Λ, Val(true); strict)
end

"""Covariance of the flattened pair data. The diagonal likelihood ignores `Λ`."""
function covariance(likelihood::DiagonalGaussianLikelihood, ::NamedTuple)
    return Diagonal(_flatten(likelihood.layout.variance))
end

function _dense_covariance_from_moment(
        likelihood::DenseGaussianLikelihood,
        moment::AbstractMatrix{<:Real}
    )
    layout = likelihood.layout
    variance = layout.variance
    duration = year_to_second(layout.observation_time)
    scale = NORMALIZED_ORF_SCALE^2 / duration
    npair, nfreq = size(variance)
    T = promote_type(eltype(variance), eltype(moment))
    cov = zeros(T, npair * nfreq, npair * nfreq)
    @inbounds for pair in 1:npair, bin in 1:nfreq

        row = (pair - 1) * nfreq + bin
        cov[row, row] = variance[pair, bin]
        for other in 1:npair, other_bin in 1:nfreq

            column = (other - 1) * nfreq + other_bin
            cov[row, column] += scale *
                likelihood.generalized_overlap[
                pair, bin, other, other_bin,
            ] *
                moment[bin, other_bin]
        end
    end
    return 0.5 .* (cov .+ transpose(cov))
end

function covariance(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    return _dense_covariance_from_moment(likelihood, intensity_second_moment(likelihood.model, Λ))
end

function _log_density(mean::AbstractVector, observed::AbstractVector, cov::AbstractMatrix)
    residual = observed .- mean
    factor = cholesky(Symmetric(cov); check = false)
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
    return _log_density(mean, observed, cov)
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
    return _dense_log_likelihood(
        likelihood,
        spectral_density(likelihood.model, Λ),
        intensity_second_moment(likelihood.model, Λ)
    )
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

"""
    cross_correlation_estimator(pair_spectral_density, network, frequencies)

Inverse-variance combination of pair spectra. Its mean is `S_h` when each pair
measures `γ_ab S_h`.
"""
function cross_correlation_estimator(
        pair_spectral_density::AbstractMatrix{<:Real},
        network::Network,
        frequencies::AbstractVector{<:Real}
    )
    pair_list = detector_pairs(network)
    isempty(pair_list) &&
        throw(ArgumentError("cross_correlation_estimator requires at least two detectors"))
    frequencies = Float64.(collect(frequencies))
    size(pair_spectral_density) == (length(pair_list), length(frequencies)) ||
        throw(DimensionMismatch("pair_spectral_density must have shape (npair, nfreq)"))
    numerator = zeros(length(frequencies))
    denominator = zeros(length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = network[first]
        detector_2 = network[second]
        overlap = overlap_reduction_function(detector_1.detector, detector_2.detector, frequencies)
        product = psd.(frequencies, detector_1.psd; outside = :inf) .* psd.(frequencies, detector_2.psd; outside = :inf)
        weight = overlap ./ product
        numerator .+= weight .* pair_spectral_density[index, :]
        denominator .+= weight .* overlap
    end
    spectrum = zeros(length(frequencies))
    for bin in eachindex(spectrum)
        if denominator[bin] > 0
            spectrum[bin] = numerator[bin] / denominator[bin]
        end
    end
    return spectrum
end

# Gaussian likelihoods of detector-pair cross powers.
# Observation time is in years at this boundary. The diagonal likelihood is the
# only one with an amplitude estimator: the dense covariance is not yet shown
# to stay multiplicative in one amplitude.

"""Pair cross powers `Y[pair, frequency]` and the normalized overlaps that predict them."""
struct _PairLayout
    overlap::Matrix{Float64}
    sigma::Matrix{Float64}
    observed::Matrix{Float64}
    frequencies::Vector{Float64}
    observation_time::Float64
end

function _pair_layout(model, detectors, frequencies, observed, observation_time)
    observation_time > 0 || throw(ArgumentError("observation_time must be positive"))
    network = Network(detectors)
    pair_list = pairs(network)
    by_name = Dict(detector.name => detector for detector in network.detectors)
    frequencies = Float64.(collect(frequencies))
    npair = length(pair_list)
    nfreq = length(frequencies)
    size(observed) == (npair, nfreq) ||
        throw(DimensionMismatch("observed must have shape (npair, nfreq)"))
    overlap = Matrix{Float64}(undef, npair, nfreq)
    sigma = Matrix{Float64}(undef, npair, nfreq)
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = by_name[first]
        detector_2 = by_name[second]
        overlap[index, :] = overlap_reduction_function(frequencies, detector_1, detector_2)
        sigma[index, :] = pair_cross_power_std(
            detector_1.psd(frequencies), detector_2.psd(frequencies), frequencies;
            observation_time
        )
    end
    return _PairLayout(
        overlap, sigma, Float64.(observed), frequencies, Float64(observation_time))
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
    DiagonalGaussianLikelihood(model, detectors, frequencies, observed; observation_time)

Gaussian likelihood of pair cross powers with detector noise only. `observed`
has shape `(npair, nfreq)` in [`pairs`](@ref) order. `observation_time` is in years.
"""
struct DiagonalGaussianLikelihood{M}
    model::M
    layout::_PairLayout
end

function DiagonalGaussianLikelihood(
        model,
        detectors,
        frequencies,
        observed;
        observation_time::Real
)
    return DiagonalGaussianLikelihood(
        model, _pair_layout(model, detectors, frequencies, observed, observation_time))
end

"""
    DenseGaussianLikelihood(model, detectors, frequencies, observed, sky; observation_time)

The diagonal likelihood plus the intensity second moment contracted with the
generalized overlap of `sky`.
"""
struct DenseGaussianLikelihood{M}
    model::M
    layout::_PairLayout
    generalized_overlap::Array{Float64, 4}
end

function DenseGaussianLikelihood(
        model,
        detectors,
        frequencies,
        observed,
        sky::SkySample;
        observation_time::Real
)
    layout = _pair_layout(model, detectors, frequencies, observed, observation_time)
    overlap = generalized_overlap_reduction_function(frequencies, detectors, sky)
    return DenseGaussianLikelihood(model, layout, overlap)
end

"""Expected pair cross powers `γ_ab(f) S_h(f)`, shape `(npair, nfreq)`."""
function mean_cross_power(
        likelihood::Union{
            DiagonalGaussianLikelihood, DenseGaussianLikelihood}, Λ::NamedTuple)
    return _mean_cross_power(likelihood.layout, spectral_density(likelihood.model, Λ))
end

"""Covariance of the flattened pair data. The diagonal likelihood ignores `Λ`."""
function covariance(likelihood::DiagonalGaussianLikelihood, ::NamedTuple)
    return Diagonal(_flatten(likelihood.layout.sigma .^ 2))
end

function covariance(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    layout = likelihood.layout
    variance = layout.sigma .^ 2
    moment = intensity_second_moment(likelihood.model, Λ)
    duration = layout.observation_time * SECONDS_PER_YEAR
    scale = NORMALIZED_ORF_SCALE^2 / duration
    npair, nfreq = size(variance)
    covariance = zeros(npair * nfreq, npair * nfreq)
    for pair in 1:npair, bin in 1:nfreq

        row = (pair - 1) * nfreq + bin
        covariance[row, row] = variance[pair, bin]
        for other in 1:npair, other_bin in 1:nfreq

            column = (other - 1) * nfreq + other_bin
            covariance[row, column] += scale *
                                       likelihood.generalized_overlap[
                                           pair, bin, other, other_bin] *
                                       moment[bin, other_bin]
        end
    end
    return 0.5 .* (covariance .+ transpose(covariance))
end

function _log_density(mean::AbstractVector, observed::AbstractVector, covariance::AbstractMatrix)
    residual = observed .- mean
    factor = cholesky(Symmetric(covariance))
    whitened = factor.L \ residual
    log_det = 2 * sum(log, diag(factor.L))
    return -0.5 * (sum(abs2, whitened) + log_det + length(mean) * log(2π))
end

function _diagonal_log_likelihood(mean, observed, variance)
    T = promote_type(eltype(mean), eltype(observed), eltype(variance))
    chi2 = zero(T)
    log_det = zero(T)
    n = 0
    for index in eachindex(mean, observed, variance)
        chi2 += abs2(observed[index] - mean[index]) / variance[index]
        log_det += log(variance[index])
        n += 1
    end
    return -0.5 * (chi2 + log_det + n * log(2π))
end

"""Gaussian log likelihood of the stored pair data."""
function log_likelihood(likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple)
    # Elementwise residuals: the covariance is diagonal and independent of `Λ`,
    # so a dense factorization would be quadratic storage and cubic work per
    # density evaluation, including every amplitude-marginalization node.
    return _diagonal_log_likelihood(
        mean_cross_power(likelihood, Λ),
        likelihood.layout.observed,
        likelihood.layout.sigma .^ 2
    )
end

function log_likelihood(likelihood::DenseGaussianLikelihood, Λ::NamedTuple)
    mean = _flatten(mean_cross_power(likelihood, Λ))
    observed = _flatten(likelihood.layout.observed)
    return _log_density(mean, observed, covariance(likelihood, Λ))
end

"""
    amplitude_weights(likelihood::DiagonalGaussianLikelihood, Λ)

Weights of the unbiased amplitude estimator. Refused for a dense covariance,
which is not known to stay multiplicative in one amplitude.
"""
function amplitude_weights(likelihood::DiagonalGaussianLikelihood, Λ::NamedTuple)
    mean = _flatten(mean_cross_power(likelihood, Λ))
    variance = _flatten(likelihood.layout.sigma .^ 2)
    projected = mean ./ variance
    return projected ./ dot(projected, mean)
end

function amplitude_weights(::DenseGaussianLikelihood, ::NamedTuple)
    throw(ArgumentError(
        "amplitude weights are only defined for DiagonalGaussianLikelihood"))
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
    cross_correlation_estimator(pair_spectral_density, frequencies, detectors)

Inverse-variance combination of pair spectra. Its mean is `S_h` when each pair
measures `γ_ab S_h`.
"""
function cross_correlation_estimator(
        pair_spectral_density::AbstractMatrix{<:Real},
        frequencies::AbstractVector{<:Real},
        detectors
)
    network = Network(detectors)
    pair_list = pairs(network)
    by_name = Dict(detector.name => detector for detector in network.detectors)
    frequencies = Float64.(collect(frequencies))
    size(pair_spectral_density, 1) == length(pair_list) ||
        throw(DimensionMismatch("pair axis must follow pairs(network)"))
    numerator = zeros(length(frequencies))
    denominator = zeros(length(frequencies))
    for (index, (first, second)) in enumerate(pair_list)
        detector_1 = by_name[first]
        detector_2 = by_name[second]
        overlap = overlap_reduction_function(frequencies, detector_1, detector_2)
        product = detector_1.psd(frequencies) .* detector_2.psd(frequencies)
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

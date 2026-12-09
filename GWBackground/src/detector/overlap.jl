# Normalized isotropic ORF from the detector response tensors.
# γ = 1 for co-located, co-aligned, L-shaped detectors. The sky average uses the
# contraction F₊₁ F₊₂ + Fₓ₁ Fₓ₂, which is independent of polarization angle.

const NORMALIZED_ORF_SCALE = 5 / 2

"""
    SkySample(right_ascension, declination, weight)

Isotropic sky directions in radians. `weight` sums to one and is the measure
`dΩ / 4π`. Generalized overlaps are a function of this sample, so two calls
with the same sample agree without sharing a random stream.
"""
struct SkySample
    right_ascension::Vector{Float64}
    declination::Vector{Float64}
    weight::Vector{Float64}
end

function SkySample(
        right_ascension::AbstractVector{<:Real},
        declination::AbstractVector{<:Real},
        weight::AbstractVector{<:Real}
)
    length(right_ascension) == length(declination) == length(weight) ||
        throw(DimensionMismatch("sky coordinates and weights must have the same length"))
    weights = Float64.(weight)
    abs(sum(weights) - 1) < 1.0e-8 ||
        throw(ArgumentError("sky weights must sum to 1"))
    return SkySample(Float64.(right_ascension), Float64.(declination), weights)
end

function _isotropic_sky(n_mu::Integer, n_phi::Integer)
    n = n_mu * n_phi
    right_ascension = Vector{Float64}(undef, n)
    declination = Vector{Float64}(undef, n)
    weight = Vector{Float64}(undef, n)
    dμ = 2 / n_mu
    dφ = 2π / n_phi
    k = 1
    for i in 1:n_mu
        μ = -1 + (i - 0.5) * dμ
        δ = asin(μ)
        for j in 1:n_phi
            right_ascension[k] = (j - 0.5) * dφ
            declination[k] = δ
            weight[k] = (dμ * dφ) / (4π)
            k += 1
        end
    end
    return SkySample(right_ascension, declination, weight)
end

const _SKY = _isotropic_sky(48, 96)

function _sky_antenna(
        tensor::AbstractMatrix{<:Real},
        location::NTuple{3, <:Real},
        sky::SkySample = _SKY
)
    n = length(sky.weight)
    plus = Vector{Float64}(undef, n)
    cross = Vector{Float64}(undef, n)
    delay = Vector{Float64}(undef, n)
    for k in 1:n
        plus[k],
        cross[k] = antenna_pattern(
            tensor, 0.0;
            right_ascension = sky.right_ascension[k],
            declination = sky.declination[k],
            polarization_angle = 0.0
        )
        delay[k] = time_delay_from_geocenter(
            location, 0.0;
            right_ascension = sky.right_ascension[k],
            declination = sky.declination[k]
        )
    end
    return plus, cross, delay
end

"""
    isotropic_overlap_reduction_function(frequencies, first, second) -> Vector{Float64}

Normalized overlap reduction function of two [`DetectorGeometry`](@ref) values.
Elevation and both arm tilts enter through [`response_tensor`](@ref) and
[`detector_location`](@ref).
"""
function isotropic_overlap_reduction_function(
        frequencies::AbstractVector{<:Real},
        first::DetectorGeometry,
        second::DetectorGeometry,
        sky::SkySample = _SKY
)
    plus_1, cross_1, delay_1 = _sky_antenna(response_tensor(first), detector_location(first), sky)
    plus_2, cross_2, delay_2 = _sky_antenna(response_tensor(second), detector_location(second), sky)
    geometric = @. plus_1 * plus_2 + cross_1 * cross_2
    relative_delay = delay_1 .- delay_2
    weight = sky.weight
    out = Vector{Float64}(undef, length(frequencies))
    for (i, frequency) in enumerate(frequencies)
        acc = 0.0
        @inbounds for k in eachindex(geometric)
            acc += weight[k] * geometric[k] * cos(2π * frequency * relative_delay[k])
        end
        out[i] = NORMALIZED_ORF_SCALE * acc
    end
    return out
end

"""
    generalized_overlap_reduction_function(frequencies, detectors, sky) -> Array{Float64,4}

`Γ[p, k, q, l]`, the sky average of the product of pair responses on `sky`.
The average is `4 ∫ dΩ/4π`, matching the unpolarized Stokes `II` overlap.
"""
function generalized_overlap_reduction_function(
        frequencies::AbstractVector{<:Real},
        detectors::AbstractVector{<:Detector},
        sky::SkySample
)
    geometries = [detector_geometry(detector) for detector in detectors]
    antenna = [_sky_antenna(response_tensor(geometry), detector_location(geometry), sky)
               for geometry in geometries]
    pair_list = pairs(Network(detectors))
    by_name = Dict(detector.name => i for (i, detector) in enumerate(detectors))
    nfreq = length(frequencies)
    npair = length(pair_list)
    response = zeros(npair, nfreq, length(sky.weight))
    for (p, (name_a, name_b)) in enumerate(pair_list)
        plus_a, cross_a, delay_a = antenna[by_name[name_a]]
        plus_b, cross_b, delay_b = antenna[by_name[name_b]]
        geometric = @. plus_a * plus_b + cross_a * cross_b
        relative_delay = delay_a .- delay_b
        for (k, frequency) in enumerate(frequencies)
            @inbounds for direction in eachindex(geometric)
                response[p, k, direction] = geometric[direction] *
                                            cos(2π * frequency * relative_delay[direction])
            end
        end
    end
    overlap = zeros(npair, nfreq, npair, nfreq)
    for direction in eachindex(sky.weight)
        weight = 4 * sky.weight[direction]
        for p in 1:npair, k in 1:nfreq

            left = weight * response[p, k, direction]
            for q in 1:npair, l in 1:nfreq

                overlap[p, k, q, l] += left * response[q, l, direction]
            end
        end
    end
    return overlap
end

"""
    overlap_reduction_function(frequencies, detector_1, detector_2)

Normalized isotropic ORF of one detector pair, including elevation and tilt.
"""
function overlap_reduction_function(
        frequencies::AbstractVector{<:Real},
        detector_1::Detector,
        detector_2::Detector
)
    return isotropic_overlap_reduction_function(
        frequencies, detector_geometry(detector_1), detector_geometry(detector_2))
end

"""
    pairwise_overlap_reduction_function(frequencies, detectors)

`Γ[i, j, f]` with shape `(n_detector, n_detector, nfreq)`.
"""
function pairwise_overlap_reduction_function(
        frequencies::AbstractVector{<:Real},
        detectors::AbstractVector{<:Detector}
)
    det_list = collect(detectors)
    n = length(det_list)
    nfreq = length(frequencies)
    out = zeros(Float64, n, n, nfreq)
    for i in 1:n
        for j in i:n
            orf = overlap_reduction_function(frequencies, det_list[i], det_list[j])
            out[i, j, :] .= orf
            out[j, i, :] .= orf
        end
    end
    return out
end

"""
    Network(detectors)

Detectors with unique names. [`pairs`](@ref) walks unordered pairs in sorted-name order.
"""
struct Network
    detectors::Vector{Detector}
    function Network(detectors::AbstractVector{<:Detector})
        names = [detector.name for detector in detectors]
        length(unique(names)) == length(names) ||
            throw(ArgumentError("detector names must be unique"))
        return new(collect(Detector, detectors))
    end
end

"""`load_detector(name)` is [`Detector`](@ref)`(name)`."""
load_detector(name::AbstractString; kwargs...) = Detector(name; kwargs...)

"""
    select_network(names, detectors) -> Network

Keep `names`, in that order.
"""
function select_network(names, detectors)
    by_name = Dict(detector.name => detector for detector in detectors)
    chosen = Detector[]
    for name in names
        haskey(by_name, String(name)) ||
            throw(ArgumentError("network is missing detector $(repr(name))"))
        push!(chosen, by_name[String(name)])
    end
    return Network(chosen)
end

"""Unordered detector pairs in sorted-name order."""
function pairs(network::Network)
    names = sort([detector.name for detector in network.detectors])
    return [(names[i], names[j]) for i in 1:length(names) for j in (i + 1):length(names)]
end

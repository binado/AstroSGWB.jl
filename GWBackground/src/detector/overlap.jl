# Normalized isotropic ORF from the detector response tensors.
# γ = 1 for co-located, co-aligned, L-shaped detectors. The closed form is the
# tensor contraction of Allen & Romano, Phys. Rev. D 59, 102001 (1999), eq. (75).
# A caller-supplied sky sample remains available for the same integral and for
# the generalized (frequency–frequency) overlap.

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
    function SkySample(
            right_ascension::AbstractVector{<:Real},
            declination::AbstractVector{<:Real},
            weight::AbstractVector{<:Real}
        )
        length(right_ascension) == length(declination) == length(weight) ||
            throw(DimensionMismatch("sky coordinates and weights must have the same length"))
        weights = Float64.(weight)
        all(>=(0), weights) || throw(ArgumentError("sky weights must be non-negative"))
        abs(sum(weights) - 1) < 1.0e-8 ||
            throw(ArgumentError("sky weights must sum to 1"))
        return new(Float64.(right_ascension), Float64.(declination), weights)
    end
end

function _sky_antenna(
        tensor::AbstractMatrix{<:Real},
        location::NTuple{3, <:Real},
        sky::SkySample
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

# Spherical Bessel combinations in Allen & Romano eq. (76). The direct form
# cancels through O(α²), so a small separation uses the even series instead.
function _overlap_coefficients(α::Real)
    if abs(α) < 0.3
        α2 = α * α
        α4 = α2 * α2
        α6 = α4 * α2
        α8 = α4 * α4
        j0 = 1 - α2 / 6 + α4 / 120 - α6 / 5040 + α8 / 362880
        j1_over_α = 1 / 3 - α2 / 30 + α4 / 840 - α6 / 45360 + α8 / 3991680
        j2_over_α2 = 1 / 15 - α2 / 210 + α4 / 7560 - α6 / 498960 + α8 / 51891840
        return (
            5 * j0 - 10 * j1_over_α + 5 * j2_over_α2,
            -10 * j0 + 40 * j1_over_α - 50 * j2_over_α2,
            2.5 * j0 - 25 * j1_over_α + 87.5 * j2_over_α2,
        )
    end
    α2 = α * α
    sine = sin(α)
    cosine = cos(α)
    j0 = sine / α
    j1 = sine / α2 - cosine / α
    j2 = (3 / α2 - 1) * sine / α - 3 * cosine / α2
    inv = 1 / (2 * α2)
    return (
        inv * (10 * α2 * j0 - 20 * α * j1 + 10 * j2),
        inv * (-20 * α2 * j0 + 80 * α * j1 - 100 * j2),
        inv * (5 * α2 * j0 - 50 * α * j1 + 175 * j2),
    )
end

function _pair_contractions(first::DetectorGeometry, second::DetectorGeometry)
    left = response_tensor(first)
    right = response_tensor(second)
    origin = detector_location(first)
    destination = detector_location(second)
    separation = (
        origin[1] - destination[1],
        origin[2] - destination[2],
        origin[3] - destination[3],
    )
    distance = sqrt(separation[1]^2 + separation[2]^2 + separation[3]^2)
    direction = distance == 0 ? (0.0, 0.0, 0.0) :
        (
            separation[1] / distance, separation[2] / distance, separation[3] / distance,
        )
    contract = sum(left .* right)
    left_arm = ntuple(
        i -> left[i, 1] * direction[1] + left[i, 2] * direction[2] +
            left[i, 3] * direction[3],
        3
    )
    right_arm = ntuple(
        i -> right[i, 1] * direction[1] + right[i, 2] * direction[2] +
            right[i, 3] * direction[3],
        3
    )
    mixed = left_arm[1] * right_arm[1] + left_arm[2] * right_arm[2] +
        left_arm[3] * right_arm[3]
    quartic = (
        direction[1] * left_arm[1] + direction[2] * left_arm[2] +
            direction[3] * left_arm[3]
    ) *
        (
        direction[1] * right_arm[1] + direction[2] * right_arm[2] +
            direction[3] * right_arm[3]
    )
    return contract, mixed, quartic, distance
end

"""
    isotropic_overlap_reduction_function(first, second, frequencies) -> Vector{Float64}

Normalized overlap reduction function of two [`DetectorGeometry`](@ref) values.
Elevation and both arm tilts enter through [`response_tensor`](@ref) and
[`detector_location`](@ref). The value is the Allen–Romano closed form, so it
does not depend on a sky grid.
"""
function isotropic_overlap_reduction_function(
        first::DetectorGeometry,
        second::DetectorGeometry,
        frequencies::AbstractVector{<:Real}
    )
    contract, mixed, quartic, distance = _pair_contractions(first, second)
    out = Vector{Float64}(undef, length(frequencies))
    for (i, frequency) in enumerate(frequencies)
        α = 2π * frequency * distance / SPEED_OF_LIGHT
        ρ1, ρ2, ρ3 = _overlap_coefficients(α)
        out[i] = ρ1 * contract + ρ2 * mixed + ρ3 * quartic
    end
    return out
end

"""
Quadrature of the same normalized overlap on `sky`. `weight` is `dΩ / 4π`.
The closed form above is the production value; pass a sky sample only to
compare a chosen quadrature.
"""
function isotropic_overlap_reduction_function(
        first::DetectorGeometry,
        second::DetectorGeometry,
        frequencies::AbstractVector{<:Real},
        sky::SkySample
    )
    plus_1, cross_1,
        delay_1 = _sky_antenna(response_tensor(first), detector_location(first), sky)
    plus_2, cross_2,
        delay_2 = _sky_antenna(response_tensor(second), detector_location(second), sky)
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
    generalized_overlap_reduction_function(detectors, frequencies, sky) -> Array{Float64,4}

`Γ[p, k, q, l]`, the sky average of the product of pair responses on `sky`.
The average is `4 ∫ dΩ/4π`, matching the unpolarized Stokes `II` overlap.
"""
function generalized_overlap_reduction_function(
        detectors::AbstractVector{<:Detector},
        frequencies::AbstractVector{<:Real},
        sky::SkySample
    )
    geometries = [detector_geometry(detector) for detector in detectors]
    antenna = [
        _sky_antenna(response_tensor(geometry), detector_location(geometry), sky)
            for geometry in geometries
    ]
    pair_list = detector_pairs(Network(detectors))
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
    flat = reshape(response, npair * nfreq, length(sky.weight))
    weighted = flat .* (4 .* sky.weight)'
    return reshape(weighted * transpose(flat), npair, nfreq, npair, nfreq)
end

"""
    overlap_reduction_function(detector_1, detector_2, frequencies)

Normalized isotropic ORF of one detector pair, including elevation and tilt.
"""
function overlap_reduction_function(
        detector_1::Detector,
        detector_2::Detector,
        frequencies::AbstractVector{<:Real}
    )
    return isotropic_overlap_reduction_function(
        detector_geometry(detector_1), detector_geometry(detector_2), frequencies
    )
end

"""
    pairwise_overlap_reduction_function(detectors, frequencies)

`Γ[i, j, f]` with shape `(n_detector, n_detector, nfreq)`.
"""
function pairwise_overlap_reduction_function(
        detectors::AbstractVector{<:Detector},
        frequencies::AbstractVector{<:Real}
    )
    det_list = collect(detectors)
    n = length(det_list)
    nfreq = length(frequencies)
    out = zeros(Float64, n, n, nfreq)
    for i in 1:n
        for j in i:n
            orf = overlap_reduction_function(det_list[i], det_list[j], frequencies)
            out[i, j, :] .= orf
            out[j, i, :] .= orf
        end
    end
    return out
end

"""
    Network(detectors)

Detectors with unique names. [`detector_pairs`](@ref) walks unordered pairs in sorted-name order.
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
function detector_pairs(network::Network)
    names = sort([detector.name for detector in network.detectors])
    return [(names[i], names[j]) for i in 1:length(names) for j in (i + 1):length(names)]
end

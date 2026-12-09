"""
Kish effective sample size of importance `weights` as a fraction of the draw count.
Zero when every weight is zero, matching `GWBackground.relative_ess`; NaN or infinite
weights throw rather than propagating into a recorded chain variable, unless
`strict = false`, which returns `NaN` so a sampler rejects the point instead of aborting.
"""
function normalized_ess(weights::AbstractVector{<:Real}; strict::Bool = true)
    if !all(isfinite, weights)
        strict && throw(ArgumentError("importance weights must be finite"))
        return float(eltype(weights))(NaN)
    end
    total = sum(weights)
    iszero(total) && return zero(float(eltype(weights)))
    w = weights ./ total
    return inv(sum(abs2, w)) / length(w)
end

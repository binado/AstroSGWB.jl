"""
Kish effective sample size of importance `weights` as a fraction of the draw count.
Zero when every weight is zero, matching `GWBackground.relative_ess`; NaN or infinite
weights throw rather than propagating into a recorded chain variable.
"""
function normalized_ess(weights::AbstractVector{<:Real})
    all(isfinite, weights) || throw(ArgumentError("importance weights must be finite"))
    total = sum(weights)
    iszero(total) && return zero(float(eltype(weights)))
    w = weights ./ total
    return inv(sum(abs2, w)) / length(w)
end

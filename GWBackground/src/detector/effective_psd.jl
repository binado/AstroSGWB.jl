function _orf_psd_pairwise_weight(
        orf::AbstractArray{Float64, 3},
        psds::AbstractMatrix{Float64}
)
    # orf[i,j,f], psds[f, i] matches Python stacking on axis=-1
    # Returns g(f) such that network variance V(f)=1/g(f) and effective_psd(f)=sqrt(V(f)).
    nfreq = size(orf, 3)
    n_det = size(orf, 1)
    size(psds, 1) == nfreq || throw(DimensionMismatch("psds row count"))
    size(psds, 2) == n_det || throw(DimensionMismatch("psds column count"))
    out = Vector{Float64}(undef, nfreq)
    @inbounds for f in 1:nfreq
        acc = 0.0
        for i in 1:n_det
            si = 1.0 / psds[f, i]
            for j in (i + 1):n_det
                γ = orf[i, j, f]
                sj = 1.0 / psds[f, j]
                acc += si * γ^2 * sj
            end
        end
        out[f] = 0.16 * acc
    end
    return out
end

"""
    effective_psd(detectors, frequencies) -> Vector{Float64}

Network effective noise spectral density ``S_{\\mathrm{eff}}(f)`` in Hz⁻¹,

```math
S_{\\mathrm{eff}}(f) = \\left(\\frac{2}{5}\\sqrt{\\sum_{a<b}\\frac{\\gamma_{ab}(f)^2}{S_a(f) S_b(f)}}\\right)^{-1}.
```

The factor ``0.16 = (2/5)^2`` is that prefactor squared. Requires at least two detectors.
"""
function effective_psd(
        detectors::AbstractVector{<:Detector},
        frequencies::AbstractVector{<:Real}
)
    length(detectors) >= 2 ||
        throw(ArgumentError("effective_psd requires at least two detectors"))
    f = Float64.(collect(frequencies))
    orf = pairwise_overlap_reduction_function(detectors, f)
    psd_vecs = [det.psd(f) for det in detectors]
    psds = Matrix(reduce(hcat, psd_vecs)) # nfreq × n_det
    denom = _orf_psd_pairwise_weight(orf, psds)
    eff = similar(denom)
    @inbounds for i in eachindex(eff)
        if denom[i] == 0.0
            eff[i] = Inf
        else
            eff[i] = sqrt(1.0 / denom[i])
        end
    end
    return eff
end

"""
    GWBackgroundInferenceFlexiChainsExt

netCDF-write helpers for `GWBackgroundInference`, loaded when `FlexiChains` is.

Rename is `FlexiChains.map_parameters` through [`NETCDF_PARAMETER_NAMES`](@ref). Callers
convert the renamed chain to `InferenceData` and write with `to_netcdf`.
"""
module GWBackgroundInferenceFlexiChainsExt

using GWBackgroundInference: GWBackgroundInference, NETCDF_PARAMETER_NAMES
using FlexiChains: FlexiChains, FlexiChain

function GWBackgroundInference.rename_posterior_for_netcdf(chain::FlexiChain)
    return FlexiChains.map_parameters(chain) do p
        get(NETCDF_PARAMETER_NAMES, Symbol(p), Symbol(p))
    end
end

end

"""
    GWBackgroundInferenceFlexiChainsExt

netCDF-write helpers for `GWBackgroundInference`, loaded when `FlexiChains` is.

Rename is `FlexiChains.map_parameters` through [`NETCDF_PARAMETER_NAMES`](@ref). Callers
convert the renamed chain to `InferenceData` and write with `to_netcdf`.
"""
module GWBackgroundInferenceFlexiChainsExt

using GWBackgroundInference: GWBackgroundInference, NETCDF_PARAMETER_NAMES
using FlexiChains: FlexiChains, FlexiChain

function _netcdf_name(parameter)
    name = Symbol(parameter)
    new = get(NETCDF_PARAMETER_NAMES, name, name)
    isascii(String(new)) || @warn "non-ASCII parameter has no NETCDF_PARAMETER_NAMES entry; \
        the netCDF will not be diffable against astrogwb" parameter = name
    return new
end

function GWBackgroundInference.rename_posterior_for_netcdf(chain::FlexiChain)
    names = [_netcdf_name(p) for p in FlexiChains.parameters(chain)]
    allunique(names) || throw(
        ArgumentError(
            "renaming parameters for netCDF produced duplicate names: $(names)"
        )
    )
    return FlexiChains.map_parameters(_netcdf_name, chain)
end

end

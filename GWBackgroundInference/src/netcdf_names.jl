module NetCDFNames

export NETCDF_PARAMETER_NAMES

"""
    NETCDF_PARAMETER_NAMES

Unicode hyperparameter name → ASCII netCDF variable name, applied by
`GWBackgroundInference.rename_posterior_for_netcdf` on a `FlexiChain` **on write only**
(before `convert_to_inference_data`).

The Unicode names (`Ωm`, `Ξ₀`, `γ`, …) are the physics notation the Julia code and the tests use, and they stay put. Renaming happens at
the file boundary so a chain written here and a chain written by the Python `astrogwb` stack carry the same
variable names and can be diffed directly. `H0`, `w0`, and every derived name
(`total_merger_rate`, `importance_relative_ess`, …) are already ASCII and map to themselves by
falling through this map unchanged.
"""
const NETCDF_PARAMETER_NAMES = Dict(
    :Ωm => :Omega_m,
    :Ξ₀ => :xi_0,
    :Ξₙ => :xi_n,
    :γ => :gamma,
    :κ => :kappa,
    :zpeak => :z_peak,
    :R₀ => :local_merger_rate
)

end # module NetCDFNames

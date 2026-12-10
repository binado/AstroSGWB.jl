using Test
using GWBackground
using GWBackgroundInference

@test Base.get_extension(GWBackgroundInference, :GWBackgroundInferenceTuringExt) === nothing

include("test_likelihood.jl")
include("test_catalog_turing.jl")

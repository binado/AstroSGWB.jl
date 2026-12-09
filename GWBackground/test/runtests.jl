using Test
using GWBackground
using GWBackgroundImportanceModels: ModifiedPropagation, apply_gw_distance_correction!,
                                    propagation

include("parity_test_cache.jl")
include("test_io.jl")
include("test_detector.jl")
include("test_spectral_density.jl")
include("test_snr.jl")
include("test_frequency.jl")
include("test_populations.jl")
include("test_waveforms.jl")
include("test_reference_catalog.jl")
include("test_likelihood.jl")
include("test_inspiral.jl")
include("test_simulation.jl")
include("test_model_construction.jl")

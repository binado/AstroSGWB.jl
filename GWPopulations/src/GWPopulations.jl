"""
    GWPopulations

Intrinsic gravitational-wave source populations, quasi-Monte Carlo and pseudo-random
sampling (`QuasiMonteCarlo.sample`, `Random.rand`, `Distributions.logpdf`), and CSV/HDF5
catalogue I/O (`read_population_file`).
"""
module GWPopulations

using Distributions
using GWDistributions
using HDF5
import QuasiMonteCarlo
using Random

include("population.jl")
include("coba.jl")
include("io.jl")

export AbstractPopulation,
    population_components,
    population_sites,
    transform_component,
    COBA,
    COBA_SITES,
    read_population_file,
    OrderedUniformSourceMassPair,
    OrderedGaussianMassPair,
    UniformAlignedSpin,
    UniformTidal,
    UniformCosine

end

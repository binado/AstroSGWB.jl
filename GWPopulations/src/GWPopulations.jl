"""
    GWPopulations

Gravitational-wave source populations as products of named laws (`Population`), columnar
i.i.d. and quasi-Monte Carlo sampling (`draw`), column log densities (`logdensity`), physical
event pools (`draw_event_pool`), and CSV/HDF5 catalogue I/O (`read_population_file`).
"""
module GWPopulations

using Distributions
using GWDistributions
using HDF5
import QuasiMonteCarlo
using Random

include("population.jl")
include("transforms.jl")
include("coba.jl")
include("event_pool.jl")
include("io.jl")

export Population,
    population,
    combine,
    subpopulation,
    colnames,
    draw,
    logdensity,
    unit_transform,
    coba,
    extrinsic,
    IsotropicDeclination,
    draw_event_pool,
    read_population_file,
    OrderedUniformSourceMassPair,
    OrderedGaussianMassPair,
    UniformAlignedSpin,
    UniformTidal,
    UniformCosine

end

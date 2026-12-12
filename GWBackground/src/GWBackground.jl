"""
    GWBackground

Astrophysical stochastic gravitational-wave background modeling: reference catalogs,
redshift grids, detector networks and spectral-density models. Gaussian likelihoods and
Turing model construction live in the `GWBackgroundInference` package.

Production catalogs are [`ReferenceCatalog`](@ref)s built from `FrequencyDomainWaveforms`
and scored through [`CatalogModel`](@ref). Inference state is a flat hyperparameter
`NamedTuple`.
"""
module GWBackground

using DataInterpolations: LinearInterpolation
using Distributions
using FastGaussQuadrature: gausslegendre
using LinearAlgebra
using Random
using FrequencyDomainWaveforms: AbstractWaveformGenerator, approximant, hphc_fd
using GWDetectors: Detector, detector_tensor, antenna_pattern, time_delay_from_geocenter
import GWDetectors
using GWNoise: TabulatedPSD, psd
using GWDistributions
# `total_merger_rate` gains a `CatalogModel` method, so it is re-exported as model API.
import GWDistributions: total_merger_rate
using BackgroundCosmology
# Both packages export `luminosity_distance`; internal code means the cosmology one.
import BackgroundCosmology: luminosity_distance

include("redshift.jl")
include("constants.jl")
include("frequency.jl")
include("waveform.jl")
include("spectral_density.jl")
include("moments.jl")
include("catalog/reference.jl")
include("detector/network.jl")
include("detector/overlap.jl")
include("detector/effective_psd.jl")
include("detector/observation.jl")
include("inspiral.jl")
include("simulation.jl")
include("io.jl")
include("snr.jl")

# Catalog I/O
export ReferenceCatalog,
    AbstractBackgroundModel,
    CatalogModel,
    AbstractWeighting,
    UniformWeights,
    Reweighting,
    BackgroundMoments,
    background_moments,
    phinney_kernel,
    propagation_distance_ratio,
    relative_ess,
    total_merger_rate,
    intensity_second_moment,
    importance_relative_ess,
    cross_correlation_estimator,
    InspiralBackground,
    uniform_cumulative_mass_moment,
    uniform_prior_mass_moments,
    BackgroundDraw,
    project_background,
    simulate_background,
    BACKGROUND_FORMAT_VERSION

# Detector network. Detector geometry is GWDetectors.Detector and noise curves are
# GWNoise.TabulatedPSD; the overlap comes from the response tensors, so elevation and
# arm tilt enter. effective_psd is the network S_eff in Hz⁻¹.
export Network,
    isotropic_overlap_reduction_function,
    overlap_reduction_function,
    pairwise_overlap_reduction_function,
    NORMALIZED_ORF_SCALE,
    SkySample,
    generalized_overlap_reduction_function,
    stokes_overlap_reduction_functions,
    select_network,
    detector_pairs,
    effective_psd,
    gaussian_bin_scale,
    pair_cross_power_std,
    network_cross_power_std,
    frequency_bin_width

# Redshift grid
export DEFAULT_Z_GRID

# Spectral density
export spectral_density,
    inner_product,
    spectral_snr_squared,
    spectral_snr,
    per_bin_snr_squared,
    Ωgw,
    characteristic_strain,
    characteristic_noise

# Waveforms. The generators live in FrequencyDomainWaveforms; this package stores
# the face-on intensity and the tidal-parameter hook.
export polarization_power,
    supports_tidal_parameters,
    waveform_parameters

# Constants and frequency grids
export SPEED_OF_LIGHT,
    GRAVITATIONAL_CONSTANT,
    SOLAR_MASS,
    SOLAR_MASS_IN_SECONDS,
    PARSEC,
    MEGAPARSEC,
    ISCO_ALPHA,
    INCLINATION_MEAN,
    INCLINATION_RAW_SECOND_MOMENT,
    AbstractFrequencySpacing,
    LinearSpacing,
    frequency_grid,
    bin_widths

function __init__()
    _register_io_error_hint()
    return nothing
end

end

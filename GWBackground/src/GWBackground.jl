"""
    GWBackground

Astrophysical stochastic gravitational-wave background modeling: reference catalogs,
redshift grids, detector networks, spectral-density models and Gaussian likelihoods.
Turing model construction lives in the `GWBackgroundInference` package.

Production catalogs are [`ReferenceCatalog`](@ref)s built from `FrequencyDomainWaveforms`
and scored through [`CatalogModel`](@ref). Inference state is a flat hyperparameter
`NamedTuple`; detector state (banded `frequencies`, network [`effective_psd`](@ref),
observation time in years) is passed to likelihoods as flattened arrays.
"""
module GWBackground

using DataInterpolations: LinearInterpolation
using Distributions
using FastGaussQuadrature: gausslegendre
using ForwardDiff
using HDF5
using LinearAlgebra
using Random
using FrequencyDomainWaveforms: AbstractWaveformGenerator, approximant, hphc_fd
using GWDetectors: Detector, detector_tensor, antenna_pattern, time_delay_from_geocenter
import GWDetectors
using GWNoise: TabulatedPSD, psd
using GWDistributions
import GWDistributions: normalizer, source_frame_distribution, total_merger_rate
using BackgroundCosmology
# Both packages export `luminosity_distance`. The cosmology function is the one
# callers of this package have always received.
import BackgroundCosmology: luminosity_distance

include("redshift.jl")
include("populations/coba.jl")
include("populations/io.jl")
include("constants.jl")
include("frequency.jl")
include("waveform.jl")
include("spectral_density.jl")
include("forward.jl")
include("catalog/reference.jl")
include("detector/network.jl")
include("detector/overlap.jl")
include("detector/effective_psd.jl")
include("detector/observation.jl")
include("likelihood.jl")
include("inspiral.jl")
include("simulation.jl")
include("snr.jl")

# Catalog I/O
export ReferenceCatalog,
    AbstractBackgroundModel,
    CatalogModel,
    AbstractWeighting,
    UniformWeights,
    Reweighting,
    ForwardPass,
    forward,
    phinney_kernel,
    propagation_distance_ratio,
    relative_ess,
    total_merger_rate,
    intensity_second_moment,
    importance_relative_ess,
    AbstractGaussianLikelihood,
    DiagonalGaussianLikelihood,
    DenseGaussianLikelihood,
    mean_cross_power,
    covariance,
    log_likelihood,
    amplitude_weights,
    amplitude_estimate,
    amplitude_variance,
    cross_correlation_estimator,
    InspiralBackground,
    uniform_cumulative_mass_moment,
    uniform_prior_mass_moments,
    BackgroundDraw,
    project_background,
    simulate_background,
    write_background,
    read_background,
    read_population_file,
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
    select_network,
    detector_pairs,
    effective_psd,
    gaussian_bin_scale,
    pair_cross_power_std,
    network_cross_power_std,
    frequency_bin_width

# Cosmology. Names and `(c, z)` argument order are BackgroundCosmology.jl's.
# `distance_and_volume_grid` still returns all-sky `differential_comoving_volume`.
export AbstractCosmology,
    FlatLCDM,
    FlatWCDM,
    FlatW0WaCDM,
    E,
    w,
    cosmology,
    comoving_radial_distance,
    comoving_volume_element,
    luminosity_distance,
    distance_and_volume_grid,
    hubble_distance,
    hubble_constant_si,
    H0,
    Ωm

# Redshift & population
export madau_dickinson_source_frame_distribution,
    MadauDickinsonSourceFrame,
    source_frame_distribution,
    DEFAULT_Z_GRID,
    InterpolatedDistribution,
    normalizer

# Priors
export OrderedUniformSourceMassPair,
    OrderedGaussianMassPair,
    UniformAlignedSpin,
    UniformTidal,
    UniformCosine,
    COBA,
    COBA_SITES,
    AlignedSpinChiSimple,
    AbstractSourceFrame,
    RedshiftInterpolatedDistribution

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

# Time conversions
export JULIAN_YEAR_SEC,
    year_to_second,
    second_to_year

end

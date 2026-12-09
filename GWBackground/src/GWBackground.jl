"""
    GWBackground

Astrophysical stochastic gravitational-wave background modeling: importance
sampling, redshift grids, and spectral-density forward models. Turing model construction lives in the
`GWBackgroundInference` package (see the `GWBackgroundInference/` directory in the repository).

An [`SGWBCatalog`](@ref) is an in-memory carrier of per-sample source parameters,
the shared frequency axis, and a `(nfreq, nsamples)` polarization-power matrix
`|h_+|² + |h_×|²`. PlusCross `waveform_catalog` v1 files are not read. New catalogs
will be `ReferenceCatalog`s built from `FrequencyDomainWaveforms`.

As loaded the polarization-power matrix is referenced to the **electromagnetic** luminosity distance
(before the fiducial `(D_L/D_gw)²` factor). Call
`GWBackgroundImportanceModels.apply_gw_distance_correction!` at the fiducial propagation before
preparing an importance model; the log-weights carry the compensating `+2 log Ξ_fid` term
unconditionally, so skipping the call under a non-GR fiducial biases the fit by `Ξ_fid²`.
The correction is **not idempotent**: an in-place call mutates the catalog it is given,
so reactive/Pluto call sites should use the out-of-place
`GWBackgroundImportanceModels.apply_gw_distance_correction`.

The catalog also carries the inclination-averaging convention: [`average_mode`](@ref)
derives it from the `inclination` column, and it must be threaded to
[`spectral_density`](@ref) and to Turing model construction.

Callers define an importance adapter (or use one from `GWBackgroundImportanceModels`),
fiducial hyperparameters, and a catalog sample adapter in Julia, then pass raw catalog
`polarization_power`, restructured `samples`, and fiducials explicitly. Prepared importance models
cache proposal log-probabilities, redshift interpolants, and rate metadata; detector
state (banded `frequencies`, network [`effective_psd`](@ref), observation time in years) is
passed to inference entry points as flattened arrays.
Inference state is a flat hyperparameter `NamedTuple`. The caller-owned model contract and
Turing integration live in `GWBackgroundInference`; this package provides the reusable physics
and array kernels used to implement that contract.
"""
module GWBackground

using DataInterpolations: LinearInterpolation
using Distributions
using FastGaussQuadrature: gausslegendre
using ForwardDiff
using HDF5
using LinearAlgebra
using Random
using TOML
using FrequencyDomainWaveforms: AbstractWaveformGenerator, approximant, hphc_fd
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
include("catalog/catalog.jl")
include("catalog/reference.jl")
include("samples.jl")
include("detector/psd.jl")
include("detector/detector.jl")
include("detector/geometry.jl")
include("detector/antenna.jl")
include("detector/overlap.jl")
include("detector/effective_psd.jl")
include("detector/observation.jl")
include("likelihood.jl")
include("inspiral.jl")
include("simulation.jl")
include("snr.jl")

# Types
export redshift

# Catalog I/O
export SGWBCatalog,
       average_mode,
       ReferenceCatalog,
       CatalogModel,
       Reweighting,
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

# Detector network. The overlap comes from the response tensors, so elevation and
# arm tilt enter. effective_psd is the network S_eff in Hz⁻¹.
export Detector,
       PowerSpectralDensity,
       default_detector_data_dir,
       DetectorGeometry,
       detector_geometry,
       detector_location,
       response_tensor,
       antenna_pattern,
       time_delay_from_geocenter,
       isotropic_overlap_reduction_function,
       overlap_reduction_function,
       pairwise_overlap_reduction_function,
       NORMALIZED_ORF_SCALE,
       Network,
       SkySample,
       generalized_overlap_reduction_function,
       load_detector,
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
       AbstractAverageMode,
       AnalyticInclination,
       CatalogInclination,
       inclination_factor,
       average_mode_config_name,
       average_mode_type,
       SUPPORTED_AVERAGE_MODES,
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

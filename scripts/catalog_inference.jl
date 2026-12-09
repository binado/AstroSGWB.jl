# Constructs a CatalogModel, a diagonal pair likelihood, and the Turing model.
# Does not sample. From the repository root:
#   julia --project=scripts/run scripts/catalog_inference.jl

using GWBackground:
                    CatalogModel,
                    Detector,
                    DiagonalGaussianLikelihood,
                    FlatLCDM,
                    Network,
                    ReferenceCatalog,
                    detector_pairs,
                    luminosity_distance,
                    mean_cross_power
using GWBackgroundInference: gwbackground_turing_model
using Distributions: Uniform
using Turing

@model function catalog_prior()
    H0 ~ Uniform(40.0, 100.0)
    Ωm ~ Uniform(0.1, 0.5)
    R₀ ~ Uniform(10.0, 80.0)
    return (; H0, Ωm, R₀)
end

function catalog_inference(;
        frequencies = range(20.0; step = 10.0, length = 8),
        detectors = [Detector("H1"), Detector("L1")],
        fiducials = (; H0 = 67.66, Ωm = 0.3, R₀ = 30.0),
        observation_time = 1.0
)
    reference_redshift = 0.05
    reference = ReferenceCatalog(;
        frequencies,
        intensity = fill(1.0e-46, length(frequencies), 2),
        intrinsic = (mass_1 = [30.0, 36.0], mass_2 = [20.0, 29.0]),
        proposal_log_prob = zeros(2),
        reference_redshift,
        reference_distance = luminosity_distance(
            FlatLCDM(fiducials.H0, fiducials.Ωm), reference_redshift)
    )
    model = CatalogModel(
        reference;
        frequencies,
        num_redshift_nodes = 8,
        merger_rate = (redshift, Λ) -> fill(Λ.R₀, length(redshift)),
        minimum_redshift = reference_redshift,
        maximum_redshift = 2.0,
        target_matches_proposal = true
    )
    npair = length(detector_pairs(Network(detectors)))
    provisional = DiagonalGaussianLikelihood(
        model, detectors, frequencies, zeros(npair, length(frequencies));
        observation_time)
    signal = mean_cross_power(provisional, fiducials)
    likelihood = DiagonalGaussianLikelihood(
        model, detectors, frequencies, signal; observation_time)
    turing_model = gwbackground_turing_model(likelihood, catalog_prior()) |
                   (; R₀ = fiducials.R₀)
    return (; model, likelihood, turing_model)
end

if abspath(PROGRAM_FILE) == @__FILE__
    built = catalog_inference()
    println(typeof(built.turing_model))
end

# Getting started

Clone the workspace and instantiate it with Julia 1.13:

```bash
git clone https://github.com/binado/GWBackground.jl
cd GWBackground.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Start Julia with `julia --project=.` from the repository root. A frequency grid defines the frequencies at which you evaluate spectra and detector responses. For example, this grid spans 20 to 100 Hz in 20 Hz steps:

```jldoctest
julia> using GWBackground

julia> frequencies = frequency_grid(20, 100, 5);

julia> Tuple(frequencies)
(20.0, 40.0, 60.0, 80.0, 100.0)

julia> Tuple(bin_widths(frequencies))
(20.0, 20.0, 20.0, 20.0, 20.0)
```

For a full inference example, see the [catalog-based MCMC notebook](https://github.com/binado/GWBackground.jl/blob/main/notebooks/mcmc.jl). The [segmented observation notebook](https://github.com/binado/GWBackground.jl/blob/main/notebooks/madau_dickinson.jl) simulates a binary neutron star background before fitting the population model.

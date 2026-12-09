"""
    DEFAULT_Z_GRID

Redshift integration grid used when a caller does not pass one: 256 uniformly spaced
points on [0, 20], starting at 0. This is an analysis default of this package, not a
GWDistributions constant.
"""
const DEFAULT_Z_GRID = collect(LinRange(0.0, 20.0, 256))

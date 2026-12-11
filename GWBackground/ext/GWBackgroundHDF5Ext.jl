module GWBackgroundHDF5Ext

using GWBackground: GWBackground, BackgroundDraw, BACKGROUND_FORMAT_VERSION
using HDF5: attrs, h5open

function GWBackground._write_hdf5(path::AbstractString, draw::BackgroundDraw)
    h5open(path, "w") do file
        attrs(file)["format_version"] = BACKGROUND_FORMAT_VERSION
        file["frequencies"] = draw.frequencies
        file["segment_counts"] = draw.segment_counts
        file["pair_spectral_density"] = draw.pair_spectral_density
    end
    return path
end

function GWBackground._read_hdf5(path::AbstractString, ::Type{BackgroundDraw})
    return h5open(path, "r") do file
        haskey(attrs(file), "format_version") ||
            throw(ArgumentError("$path is missing the format_version attribute"))
        version = attrs(file)["format_version"]
        version == BACKGROUND_FORMAT_VERSION || throw(
            ArgumentError(
                "background format_version $(version) is not $(BACKGROUND_FORMAT_VERSION)"
            )
        )
        for key in ("frequencies", "pair_spectral_density", "segment_counts")
            haskey(file, key) ||
                throw(ArgumentError("$path is missing dataset $(repr(key))"))
        end
        BackgroundDraw(
            Float64.(read(file, "frequencies")),
            Float64.(read(file, "pair_spectral_density")),
            Int.(read(file, "segment_counts"))
        )
    end
end

end

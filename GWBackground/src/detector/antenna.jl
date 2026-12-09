"""
    antenna_pattern(response_tensor, gmst; right_ascension, declination, polarization_angle)

Plus and cross antenna factors in the LAL polarization basis. Angles are radians.
The sum of the two polarizations' products between a pair does not depend on the
polarization angle.
"""
function antenna_pattern(
        tensor::AbstractMatrix{<:Real},
        gmst::Real;
        right_ascension::Real,
        declination::Real,
        polarization_angle::Real
    )
    size(tensor) == (3, 3) ||
        throw(DimensionMismatch("response tensor must be 3×3"))
    hour = gmst - right_ascension
    ch, sh = cos(hour), sin(hour)
    cd, sd = cos(declination), sin(declination)
    cp, sp = cos(polarization_angle), sin(polarization_angle)
    x = (-cp * sh - sp * ch * sd, -cp * ch + sp * sh * sd, sp * cd)
    y = (sp * sh - cp * ch * sd, sp * ch + cp * sh * sd, cp * cd)
    dx = (
        tensor[1, 1] * x[1] + tensor[1, 2] * x[2] + tensor[1, 3] * x[3],
        tensor[2, 1] * x[1] + tensor[2, 2] * x[2] + tensor[2, 3] * x[3],
        tensor[3, 1] * x[1] + tensor[3, 2] * x[2] + tensor[3, 3] * x[3],
    )
    dy = (
        tensor[1, 1] * y[1] + tensor[1, 2] * y[2] + tensor[1, 3] * y[3],
        tensor[2, 1] * y[1] + tensor[2, 2] * y[2] + tensor[2, 3] * y[3],
        tensor[3, 1] * y[1] + tensor[3, 2] * y[2] + tensor[3, 3] * y[3],
    )
    plus = x[1] * dx[1] + x[2] * dx[2] + x[3] * dx[3] -
        (y[1] * dy[1] + y[2] * dy[2] + y[3] * dy[3])
    cross = x[1] * dy[1] + x[2] * dy[2] + x[3] * dy[3] +
        (y[1] * dx[1] + y[2] * dx[2] + y[3] * dx[3])
    return plus, cross
end

"""
    time_delay_from_geocenter(location, gmst; right_ascension, declination)

`-n · location / c` in seconds. `location` is an Earth-fixed position in metres.
"""
function time_delay_from_geocenter(
        location::NTuple{3, <:Real},
        gmst::Real;
        right_ascension::Real,
        declination::Real
    )
    hour = gmst - right_ascension
    direction = (
        cos(declination) * cos(hour),
        -cos(declination) * sin(hour),
        sin(declination),
    )
    return -(
        location[1] * direction[1] + location[2] * direction[2] +
            location[3] * direction[3]
    ) / SPEED_OF_LIGHT
end

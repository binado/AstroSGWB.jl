"""
    DetectorGeometry

Geodetic detector geometry in radians and metres. Azimuths are clockwise from north.
Elevation and arm tilts enter the vertex location and the response tensor.
"""
struct DetectorGeometry
    latitude::Float64
    longitude::Float64
    elevation::Float64
    xarm_azimuth::Float64
    yarm_azimuth::Float64
    xarm_tilt::Float64
    yarm_tilt::Float64
end

const _WGS84_A = 6378137.0
const _WGS84_F = 1 / 298.257223563
const _WGS84_E2 = _WGS84_F * (2 - _WGS84_F)

"""Earth-fixed WGS-84 vertex location in metres, `(x, y, z)`."""
function detector_location(geometry::DetectorGeometry)
    lat = geometry.latitude
    lon = geometry.longitude
    elevation = geometry.elevation
    radius = _WGS84_A / sqrt(1 - _WGS84_E2 * sin(lat)^2)
    return (
        (radius + elevation) * cos(lat) * cos(lon),
        (radius + elevation) * cos(lat) * sin(lon),
        (radius * (1 - _WGS84_E2) + elevation) * sin(lat),
    )
end

"""
    response_tensor(geometry) -> Matrix{Float64}

Half the difference of the arm outer products, `(x⊗x - y⊗y) / 2`. Tilt lifts an arm
out of the local horizontal.
"""
function response_tensor(geometry::DetectorGeometry)
    lat = geometry.latitude
    lon = geometry.longitude
    north = (-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat))
    east = (-sin(lon), cos(lon), 0.0)
    up = (cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
    function arm(azimuth, tilt)
        horizontal = cos(tilt)
        return (
            horizontal * (cos(azimuth) * north[1] + sin(azimuth) * east[1]) +
                sin(tilt) * up[1],
            horizontal * (cos(azimuth) * north[2] + sin(azimuth) * east[2]) +
                sin(tilt) * up[2],
            horizontal * (cos(azimuth) * north[3] + sin(azimuth) * east[3]) +
                sin(tilt) * up[3],
        )
    end
    x = arm(geometry.xarm_azimuth, geometry.xarm_tilt)
    y = arm(geometry.yarm_azimuth, geometry.yarm_tilt)
    tensor = zeros(3, 3)
    for i in 1:3
        for j in 1:3
            tensor[i, j] = 0.5 * (x[i] * x[j] - y[i] * y[j])
        end
    end
    return tensor
end

"""Geometry of a [`Detector`](@ref). Angles in the detector table are degrees."""
# `Detector` arm azimuths follow the LAL/GWFast convention (degrees counter-clockwise from
# East); `DetectorGeometry` stores bearings clockwise from North, hence `90 - azimuth`.
function detector_geometry(detector::Detector)
    return DetectorGeometry(
        deg2rad(detector.latitude),
        deg2rad(detector.longitude),
        detector.elevation,
        deg2rad(90 - detector.xarm_azimuth),
        deg2rad(90 - detector.yarm_azimuth),
        deg2rad(detector.xarm_tilt),
        deg2rad(detector.yarm_tilt)
    )
end

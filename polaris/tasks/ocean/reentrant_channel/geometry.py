"""
Analytic geometry and forcing for DINO-like reentrant channel configurations

All functions take longitude and latitude in degrees so the same code can be
evaluated on a planar mesh (via ``planar_lon_lat``) or on a spherical mesh
(via ``lonCell``/``latCell``).  Formulas follow the DINO configuration of
Kamm, Deshayes and Madec (2025, GMD 18, 8091) as implemented in the DINO
NEMO code (``usrdef_zgr.F90``, ``usrdef_sbc.F90``), which differs from the
paper in a few places noted below.
"""

import numpy as np

# nodes of the NeverWorld2/DINO piecewise-cubic zonal wind stress (N m^-2)
DINO_WIND_LAT = np.array([-70.0, -45.0, -15.0, 0.0, 15.0, 45.0, 70.0])
DINO_WIND_TAU = np.array([0.0, 0.2, -0.1, -0.02, -0.1, 0.1, 0.0])


def planar_lon_lat(x, y, ref_lat, lat_south, y_south, radius):
    """
    Map planar coordinates to pseudo longitude and latitude in degrees

    Parameters
    ----------
    x, y : numpy.ndarray or xarray.DataArray
        Planar coordinates (m)

    ref_lat : float
        The latitude (degrees) at which a degree of longitude has its true
        length on the sphere

    lat_south : float
        The latitude (degrees) corresponding to ``y = y_south``

    y_south : float
        The y coordinate (m) of ``lat_south``

    radius : float
        The radius of the sphere (m)

    Returns
    -------
    lon, lat : numpy.ndarray or xarray.DataArray
        Pseudo longitude and latitude (degrees)
    """
    lon = np.rad2deg(x / (radius * np.cos(np.deg2rad(ref_lat))))
    lat = lat_south + np.rad2deg((y - y_south) / radius)
    return lon, lat


def wrap(delta, period):
    """
    Wrap a coordinate difference into ``[-period/2, period/2)``
    """
    return np.mod(delta + 0.5 * period, period) - 0.5 * period


def smooth_step(x, a, b):
    """
    The quintic smooth step of DINO Eq. A2: 0 for ``x <= a``, 1 for
    ``x >= b`` with continuous first and second derivatives
    """
    xi = np.clip((x - a) / (b - a), 0.0, 1.0)
    return xi**3 * (10.0 - 15.0 * xi + 6.0 * xi**2)


def dino_taper(x, x1, x2, length, dist):
    """
    DINO's tapered exponential profile (Eq. A1 plus the ``+ S`` term that is
    in the code but missing from the paper)

    The profile is ~0 at ``x1`` and ``x2``, rises exponentially with
    e-folding ``length`` and blends to 1 over ``dist`` from each end.  It is
    zero outside ``[x1, x2]``.
    """
    x = np.asarray(x, dtype=float)
    norm = 1.0 + np.exp(-(x2 - x1) / length)
    west = _taper_side(np.maximum(x - x1, 0.0), length, dist, norm)
    east = _taper_side(np.maximum(x2 - x, 0.0), length, dist, norm)
    g = np.minimum(west, east)
    return np.where((x >= x1) & (x <= x2), g, 0.0)


def dino_wind_stress(lat, scale=1.0):
    """
    The NeverWorld2/DINO zonal wind stress (N m^-2): piecewise cubic with
    zero slope at each node, zero poleward of +/-70 degrees
    """
    lat = np.asarray(lat, dtype=float)
    tau = np.zeros_like(lat)
    for k in range(len(DINO_WIND_LAT) - 1):
        lat0, lat1 = DINO_WIND_LAT[k], DINO_WIND_LAT[k + 1]
        tau0, tau1 = DINO_WIND_TAU[k], DINO_WIND_TAU[k + 1]
        mask = (lat >= lat0) & (lat <= lat1)
        s = (lat - lat0) / (lat1 - lat0)
        tau = np.where(
            mask, tau0 + (tau1 - tau0) * (3.0 - 2.0 * s) * s**2, tau
        )
    return scale * tau


def dino_bathymetry(
    lon,
    lat,
    sector_width,
    coast_west,
    coast_east,
    lat_south,
    lat_north,
    channel_south,
    channel_north,
    depth_max=4000.0,
    depth_min=2000.0,
    lon_length=3.0,
    lat_length=1.03,
    taper_dist=10.0,
    sill=True,
    sill_depth=2500.0,
    sill_radius=10.0,
    sill_width=4.0,
    ring_lon=0.0,
    ring_spacing=None,
):
    """
    DINO bathymetry (positive down, m), App. A and ``usrdef_zgr.F90``

    Parameters
    ----------
    lon, lat : numpy.ndarray
        Longitude and latitude (degrees).  ``lon`` is taken modulo
        ``sector_width`` with the sector boundary (the seam) at 0.

    sector_width : float
        The width of the periodic sector (degrees)

    coast_west, coast_east : float
        Longitudes (degrees, within the sector) of the basin's coasts

    lat_south, lat_north : float
        Latitudes (degrees) of the southern and northern domain walls

    channel_south, channel_north : float
        Latitudes (degrees) bounding the reentrant channel

    depth_max, depth_min : float
        The interior depth and the depth at the walls (m); the walls are
        vertical cliffs above ``depth_min``

    lon_length, lat_length : float
        e-folding lengths (degrees) of the zonal and meridional slopes.  The
        DINO code uses ``cos(70 deg) * lon_length`` for ``lat_length``
        (the paper applies the cosine to the inverse length).

    taper_dist : float
        Distance (degrees) over which each slope blends into the interior

    sill : bool
        Whether to add the semicircular Scotia-like ring east of the seam

    sill_depth, sill_radius, sill_width : float
        Crest depth (m), radius (degrees) and Gaussian width (degrees) of
        the ring, which is centred on the seam at the channel's mid-latitude

    ring_lon : float, optional
        Longitude (degrees, within the sector) of the centre of the first
        ring.  DINO puts it on the seam (0).

    ring_spacing : float, optional
        Zonal spacing (degrees) of repeated rings, starting at ``ring_lon``;
        by default, one ring per sector

    Returns
    -------
    depth : numpy.ndarray
        Bottom depth (m)
    """
    lon = np.mod(np.asarray(lon, dtype=float), sector_width)
    lat = np.asarray(lat, dtype=float)

    g_lat = dino_taper(lat, lat_south, lat_north, lat_length, taper_dist)
    g_lon = dino_taper(lon, coast_west, coast_east, lon_length, taper_dist)
    g_chan = dino_taper(
        lat, channel_south, channel_north, lon_length, taper_dist
    )
    g_lon_tilde = g_lon * (1.0 - g_chan) + g_chan
    depth = g_lat * g_lon_tilde * (depth_max - depth_min) + depth_min

    if sill:
        if ring_spacing is None:
            ring_spacing = sector_width
        dlon = wrap(lon - ring_lon, ring_spacing)
        lat_c = 0.5 * (channel_south + channel_north)
        r = np.sqrt(dlon**2 + (lat - lat_c) ** 2)
        ring = (sill_depth - depth) * np.exp(
            -(((r - sill_radius) / sill_width) ** 2)
        ) + depth
        ring = np.where(depth >= sill_depth, ring, depth)
        blend = smooth_step(dlon, 0.0, sill_width)
        depth = blend * ring + (1.0 - blend) * depth

    return depth


def continent_mask(
    dx,
    y,
    half_width,
    y_channel_south,
    y_channel_north,
    round_tips=True,
    tip_radius=None,
):
    """
    A land mask for a continent strip centred on the seam, open across the
    reentrant channel

    Parameters
    ----------
    dx : numpy.ndarray
        The x distance (m) from the seam, already wrapped by the period

    y : numpy.ndarray
        The y coordinate (m)

    half_width : float
        Half the width of the continent strip (m)

    y_channel_south, y_channel_north : float
        y coordinates (m) of the channel edges.  The continent occupies
        ``y > y_channel_north`` and ``y < y_channel_south``.

    round_tips : bool
        Whether the tips of the continent are semicircles (the strip is a
        capsule) rather than square ends

    tip_radius : float, optional
        The radius (m, or the units of ``dx``) of the rounded corners of
        each tip.  By default, it is ``half_width`` so each tip is a
        semicircle.  A smaller radius rounds only the corners, as needed for
        a continent much wider than the channel opening.

    Returns
    -------
    land : numpy.ndarray
        A boolean mask that is True on land
    """
    dx = np.abs(np.asarray(dx, dtype=float))
    y = np.asarray(y, dtype=float)
    if round_tips and tip_radius is not None:
        r = min(tip_radius, half_width)
        land_north = (dx <= half_width) & (y >= y_channel_north)
        land_south = (dx <= half_width) & (y <= y_channel_south)
        # in the r x r square at each corner, land only inside the
        # quarter circle centred r in from both the side and the tip
        x_c = half_width - r
        corner = dx > x_c
        y_n = y_channel_north + r
        y_s = y_channel_south - r
        out_north = (
            corner
            & (y < y_n)
            & (np.sqrt((dx - x_c) ** 2 + (y - y_n) ** 2) > r)
        )
        out_south = (
            corner
            & (y > y_s)
            & (np.sqrt((dx - x_c) ** 2 + (y - y_s) ** 2) > r)
        )
        land_north &= ~out_north
        land_south &= ~out_south
    elif round_tips:
        # distance to the segments x = 0, y >= y_tip (north) and
        # y <= y_tip (south), where the tips sit half a width inside
        tip_north = y_channel_north + half_width
        tip_south = y_channel_south - half_width
        dy_north = np.maximum(tip_north - y, 0.0)
        dy_south = np.maximum(y - tip_south, 0.0)
        land_north = np.sqrt(dx**2 + dy_north**2) <= half_width
        land_south = np.sqrt(dx**2 + dy_south**2) <= half_width
    else:
        land_north = (dx <= half_width) & (y >= y_channel_north)
        land_south = (dx <= half_width) & (y <= y_channel_south)
    return land_north | land_south


def dino_temperature_profile(depth):
    """
    DINO's horizontally uniform initial temperature profile (degC), a
    tropical-like profile from ``usrdef_istate.F90`` (``nn_initcase`` = 1)

    Parameters
    ----------
    depth : numpy.ndarray
        Depth (m, positive down)
    """
    z = np.asarray(depth, dtype=float)
    upper = (16.0 - 12.0 * np.tanh((z - 400.0) / 700.0)) * (
        -np.tanh((500.0 - z) / 150.0) + 1.0
    )
    lower = (
        15.0 * (1.0 - np.tanh((z - 50.0) / 1500.0))
        - 1.4 * np.tanh((z - 100.0) / 100.0)
        + 7.0 * (1500.0 - z) / 1500.0
    ) * (-np.tanh((z - 500.0) / 150.0) + 1.0)
    return 0.5 * (upper + lower)


def dino_salinity_profile(depth):
    """
    DINO's horizontally uniform initial salinity profile (g/kg) from
    ``usrdef_istate.F90`` (``nn_initcase`` = 1)

    Parameters
    ----------
    depth : numpy.ndarray
        Depth (m, positive down)
    """
    z = np.asarray(depth, dtype=float)
    upper = (36.25 - 1.13 * np.tanh((z - 305.0) / 460.0)) * (
        -np.tanh((500.0 - z) / 150.0) + 1.0
    )
    lower = (
        35.55
        + 1.25 * (5000.0 - z) / 5000.0
        - 1.62 * np.tanh((z - 60.0) / 650.0)
        + 0.2 * np.tanh((z - 35.0) / 100.0)
        + 0.2 * np.tanh((z - 1000.0) / 5000.0)
    ) * (-np.tanh((z - 500.0) / 150.0) + 1.0)
    return 0.5 * (upper + lower)


def dino_initial_ts(depth, lat, wet_depths, lat_max=70.0):
    """
    DINO's initial temperature and salinity (``nn_initcase`` = 4): the
    uniform profiles blended linearly in latitude toward their minimum
    (bottom) values, reached at ``lat_max``

    Parameters
    ----------
    depth : numpy.ndarray
        Depth (m, positive down) where T and S are wanted

    lat : numpy.ndarray
        Latitude (degrees), broadcastable against ``depth``

    wet_depths : numpy.ndarray
        Depths of every wet level, from which the minimum (bottom) values
        are taken as in DINO

    lat_max : float, optional
        The latitude of the domain's poleward walls (degrees)

    Returns
    -------
    temperature, salinity : numpy.ndarray
        Initial temperature (degC) and salinity (g/kg)
    """
    t_bot = dino_temperature_profile(wet_depths).min()
    s_bot = dino_salinity_profile(wet_depths).min()
    weight = (lat_max - np.abs(lat)) / lat_max
    temperature = (dino_temperature_profile(depth) - t_bot) * weight + t_bot
    salinity = (dino_salinity_profile(depth) - s_bot) * weight + s_bot
    return temperature, salinity


def dino_restoring_temperature(
    lat,
    t_south=-0.5,
    t_north=5.0,
    t_equator=27.0,
    lat_south=-70.0,
    lat_north=70.0,
):
    """
    DINO's annual-mean sea-surface temperature restoring target Theta*
    (degC), ``usrdef_sbc.F90`` with the seasonal term averaged out
    """
    lat = np.asarray(lat, dtype=float)
    profile = np.sin(np.pi * (lat - lat_south) / (lat_north - lat_south))
    t_pole = np.where(lat <= 0.0, t_south, t_north)
    return t_pole + (t_equator - t_pole) * profile


def dino_restoring_salinity(
    lat,
    s_south=35.0,
    s_north=35.1,
    s_equator=37.25,
    lat_south=-70.0,
    lat_north=70.0,
):
    """
    DINO's sea-surface salinity restoring target S* (g/kg),
    ``usrdef_sbc.F90``.  The code's southern and northern values are used;
    the paper has them swapped.
    """
    lat = np.asarray(lat, dtype=float)
    s_pole = np.where(lat <= 0.0, s_south, s_north)
    return (
        s_pole
        + (s_equator - s_pole)
        * (1.0 + np.cos(2.0 * np.pi * lat / (lat_north - lat_south)))
        / 2.0
        - 1.25 * np.exp(-(lat**2) / 7.5**2)
    )


def dino_shortwave_annual_mean(lat, q0=230.0, n_days=360):
    """
    DINO's annual-mean, daily-mean shortwave flux (W m^-2): the average
    over a year of ``max(q0 cos(pi (lat - 23.5 cos(2 pi t)) / 180), 0)``
    from ``usrdef_sbc.F90``
    """
    lat = np.asarray(lat, dtype=float)
    season = np.cos(2.0 * np.pi * (np.arange(n_days) + 0.5) / n_days)
    q = np.zeros_like(lat)
    for c in season:
        q += np.maximum(q0 * np.cos(np.pi * (lat - 23.5 * c) / 180.0), 0.0)
    return q / n_days


def _taper_side(dx, length, dist, norm):
    """
    One side of ``dino_taper`` as a function of the distance ``dx`` from
    the end of the interval
    """
    s = smooth_step(dx, 0.0, dist)
    return (1.0 - np.exp(-dx / length) / norm) * (1.0 - s) + s

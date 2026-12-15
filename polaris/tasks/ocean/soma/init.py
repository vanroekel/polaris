import numpy as np
import xarray as xr
from mpas_tools.io import open_dataset, write_netcdf
from mpas_tools.mesh.conversion import convert, cull
from mpas_tools.mesh.creation.sort_mesh import sort_mesh

from polaris.cf import add_cf_conventions
from polaris.constants import get_constant
from polaris.coriolis import add_coriolis_to_dataset
from polaris.mesh.reconstruct import compute_reconstruction_weights
from polaris.ocean.model import OceanIOStep
from polaris.ocean.vertical import init_vertical_coord
from polaris.ocean.vertical.grid_1d import generate_1d_grid

# Base meshes from the MPAS-Ocean mesh database, by resolution (km).  These
# are regional meshes on the sphere covering the SOMA basin.  They are
# downloaded from the MPAS-Ocean database into the local Polaris ``soma``
# database, unless they are already there.
MESH_DATABASE_URL = (
    'https://web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-ocean/'
    'mesh_database'
)
MESH_FILENAMES = {
    32: 'SOMA_32km_grid.161202.nc',
    16: 'SOMA_16km_grid.161202.nc',
    8: 'SOMA_8km_grid.161202.nc',
    4: 'SOMA_4km_grid.161202.nc',
}


class Init(OceanIOStep):
    """
    A step for culling the SOMA base mesh to the basin and creating the
    initial condition and forcing. This is a port of MPAS-Ocean's SOMA init
    mode (``ocn_init_setup_soma`` in ``mpas_ocn_init_soma.F``), which
    compass ran to create the SOMA initial state.

    Attributes
    ----------
    resolution : int
        The resolution of the base mesh in km
    """

    def __init__(self, component, resolution, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        resolution : int
            The resolution of the base mesh in km

        indir : str
            The directory the step is in, to which ``name`` will be appended
        """
        super().__init__(component=component, name='init', indir=indir)
        self.resolution = resolution
        self.add_input_file(
            filename='base_mesh.nc',
            target=MESH_FILENAMES[resolution],
            database='soma',
            url=f'{MESH_DATABASE_URL}/{MESH_FILENAMES[resolution]}',
        )

    def setup(self):
        super().setup()
        self.add_output_files_for_ocean_model_input(forcing_filename=True)
        self.add_output_file(filename='graph.info')
        self.add_output_file(filename='reconstruction_weights.nc')

    def run(self):
        """
        Run this step of the task
        """
        config = self.config
        logger = self.logger

        with open_dataset('base_mesh.nc') as ds:
            ds_base = ds.load()
        radius = _sphere_radius(ds_base)

        # analytic bathymetry; cull the cells that it marks as land
        depth = soma_bottom_depth(
            config, ds_base.latCell.values, ds_base.lonCell.values, radius
        )
        ds_base['cullCell'] = ('nCells', (depth <= 0.0).astype(int))
        ds_mesh = cull(ds_base, logger=logger, dir='.')
        # sort the cell, edge and vertex indices for better performance,
        # then make the graph file for the sorted mesh
        ds_mesh = sort_mesh(ds_mesh)
        ds_mesh = convert(
            ds_mesh, graphInfoFileName='graph.info', logger=logger
        )
        # Omega requires the mesh to be on a sphere of its own Earth radius
        ds_mesh = _rescale_sphere_radius(
            ds_mesh, get_constant('mean_radius'), logger
        )
        ds_mesh = add_coriolis_to_dataset(config, ds_mesh)
        # Omega needs vector-reconstruction weights for the culled mesh,
        # which write_horiz_mesh_dataset() merges in from this file
        logger.info('Computing vector-reconstruction weights at cells')
        ds_weights = compute_reconstruction_weights(ds_mesh, location='cell')
        write_netcdf(
            add_cf_conventions(ds_weights), 'reconstruction_weights.nc'
        )
        self.write_horiz_mesh_dataset(
            ds_mesh, self.get_horiz_mesh_filename(), config
        )
        logger.info(
            f'Culled the base mesh from {ds_base.sizes["nCells"]} to '
            f'{ds_mesh.sizes["nCells"]} cells'
        )

        lat = ds_mesh.latCell.values
        lon = ds_mesh.lonCell.values
        depth = soma_bottom_depth(config, lat, lon, radius)
        if np.any(depth <= 0.0):
            raise ValueError('The culled mesh still contains land cells')

        # full cells, snapped as in MPAS-Ocean's SOMA init mode
        ref_bottom_depth = generate_1d_grid(config)[1:]
        depth, max_level = snap_to_full_cells(depth, ref_bottom_depth)

        ds = ds_mesh.copy()
        ds['bottomDepth'] = ('nCells', depth)
        ds['ssh'] = ('nCells', np.zeros(ds.sizes['nCells']))
        init_vertical_coord(config, ds)
        # init_vertical_coord() returns the one-based maxLevelCell
        if not np.array_equal(ds.maxLevelCell.values, max_level + 1):
            raise ValueError(
                'maxLevelCell does not match the full-cell bathymetry'
            )

        temperature, salinity = soma_tracers(config, ds.refZMid.values)
        n_cells = ds.sizes['nCells']
        for name, profile in [
            ('temperature', temperature),
            ('salinity', salinity),
        ]:
            ds[name] = xr.DataArray(
                np.broadcast_to(profile, (1, n_cells, len(profile))).copy(),
                dims=('Time', 'nCells', 'nVertLevels'),
            )
        ds['normalVelocity'] = xr.DataArray(
            np.zeros((1, ds.sizes['nEdges'], ds.sizes['nVertLevels'])),
            dims=('Time', 'nEdges', 'nVertLevels'),
        )

        # Omega reads the surface restoring target from the initial state;
        # it is only used by the surface_restoring tasks, which restore
        # temperature only (as in compass).
        restoring = np.zeros((1, 2, n_cells))
        restoring[0, 0, :] = soma_restoring_temperature(config, lat)
        restoring[0, 1, :] = config.getfloat('soma', 'surface_salinity')
        ds['TracersMonthlySurfClimoCell'] = xr.DataArray(
            restoring,
            dims=('time', 'NTracers', 'NCells'),
            attrs={
                'long_name': 'surface climatology the tracers are '
                'restored toward'
            },
        )

        self.write_vert_coord_dataset(
            ds, self.get_vert_coord_filename(), config
        )
        self.write_initial_state_dataset(
            ds,
            self.get_init_filename(),
            config,
            tracer_convention='teos-10',
            lon=np.rad2deg(ds_mesh.lonCell),
            lat=np.rad2deg(ds_mesh.latCell),
        )

        forcing = soma_forcing(config, ds_mesh.latCell, radius)
        self.write_model_dataset(forcing, self.get_forcing_filename(), config)


def soma_bottom_depth(config, lat, lon, radius):
    """
    The analytic SOMA bathymetry (positive down, m), with -1 at land cells

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        Configuration options with the ``soma`` section

    lat, lon : numpy.ndarray
        Cell latitude and longitude in radians

    radius : float
        The radius of the sphere in m

    Returns
    -------
    depth : numpy.ndarray
        The bottom depth, before snapping to full cells
    """
    section = config['soma']
    lat_center = np.deg2rad(section.getfloat('center_latitude'))
    lon_center = np.deg2rad(section.getfloat('center_longitude'))
    width = section.getfloat('domain_width')
    phi = section.getfloat('phi')
    shelf_width = section.getfloat('shelf_width')
    shelf_depth = section.getfloat('shelf_depth')
    bottom_depth = config.getfloat('vertical_grid', 'bottom_depth')

    # the same (approximate) distance as MPAS-Ocean's SOMA init mode
    delta_lon = np.abs(lon - lon_center)
    delta_lon = np.where(delta_lon > np.pi, delta_lon - 2.0 * np.pi, delta_lon)
    x = delta_lon * radius * np.cos(lat)
    y = (lat - lat_center) * radius
    factor = 1.0 - (x**2 + y**2) / width**2
    depth = shelf_depth + 0.5 * (bottom_depth - shelf_depth) * (
        1.0 + np.tanh(factor / phi)
    )
    return np.where(factor > shelf_width, depth, -1.0)


def snap_to_full_cells(depth, ref_bottom_depth):
    """
    Snap the bottom depth up to the deepest layer interface above it, as in
    MPAS-Ocean's SOMA init mode. A depth below every interface but the last
    keeps its value and uses all layers.

    Parameters
    ----------
    depth : numpy.ndarray
        The positive-down bottom depth of each (ocean) cell

    ref_bottom_depth : numpy.ndarray
        The positive-down depth of the bottom of each reference layer

    Returns
    -------
    depth : numpy.ndarray
        The snapped bottom depth

    max_level : numpy.ndarray
        The zero-based index of the deepest active layer
    """
    n_levels = len(ref_bottom_depth)
    shallower = depth[:, np.newaxis] < ref_bottom_depth[np.newaxis, :]
    found = shallower.any(axis=1)
    # first layer whose bottom is below the analytic depth
    first = np.argmax(shallower, axis=1)
    if np.any(found & (first == 0)):
        raise ValueError(
            'The bottom is shallower than the first layer in some cells'
        )
    max_level = np.where(found, first - 1, n_levels - 1)
    snapped = np.where(found, ref_bottom_depth[max_level], depth)
    return snapped, max_level


def soma_tracers(config, ref_z_mid):
    """
    The SOMA temperature (degC) and salinity profiles at each layer midpoint

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        Configuration options with the ``soma`` section

    ref_z_mid : numpy.ndarray
        The reference (negative-down) depth of each layer midpoint in m

    Returns
    -------
    temperature, salinity : numpy.ndarray
        The 1D profiles
    """
    section = config['soma']
    alpha = section.getfloat('eos_linear_alpha')
    drho = section.getfloat('density_difference')
    linear = section.getfloat('density_difference_linear')
    thermocline = section.getfloat('thermocline_depth')
    t_surface = section.getfloat('surface_temperature')
    s_surface = section.getfloat('surface_salinity')
    ds_bottom = section.getfloat('salinity_difference')
    bottom_depth = config.getfloat('vertical_grid', 'bottom_depth')

    z = ref_z_mid
    density_anomaly = (1.0 - linear) * drho * np.tanh(
        z / thermocline
    ) + linear * drho * z / bottom_depth
    temperature = t_surface + density_anomaly / alpha
    salinity = s_surface + ds_bottom * (-z / bottom_depth)
    return temperature, salinity


def soma_restoring_temperature(config, lat):
    """
    The surface restoring temperature (degC), linear in latitude

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        Configuration options with the ``soma`` section

    lat : numpy.ndarray
        Cell latitude in radians
    """
    section = config['soma']
    center = section.getfloat('center_latitude')
    return section.getfloat(
        'restoring_temperature_at_center'
    ) + section.getfloat('restoring_temperature_gradient') * (
        np.rad2deg(lat) - center
    )


def soma_forcing(config, lat, radius):
    """
    The steady SOMA wind forcing, plus the zero surface fluxes that Omega's
    KPP needs to compute the surface buoyancy flux

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        Configuration options with the ``soma`` section

    lat : xarray.DataArray
        Cell latitude in radians

    radius : float
        The radius of the sphere in m

    Returns
    -------
    forcing : xarray.Dataset
        The forcing fields on cells
    """
    section = config['soma']
    lat_center = np.deg2rad(section.getfloat('center_latitude'))
    width = section.getfloat('domain_width')
    amplitude = section.getfloat('wind_stress_amplitude')

    # drop the latitude metadata (units, standard_name) from the fields
    lat = lat.drop_attrs()
    dy = radius * (lat - lat_center)
    stress = (
        amplitude
        * (1.0 - 0.5 * dy / width)
        * np.exp(-((dy / width) ** 2))
        * np.cos(np.pi * dy / width)
    )
    zeros = xr.zeros_like(lat)
    forcing = xr.Dataset()
    forcing['windStressZonal'] = stress
    forcing['windStressMeridional'] = zeros
    for name in ['windStressZonal', 'windStressMeridional']:
        forcing[name].attrs['units'] = 'N m-2'
    # KPP uses ice fraction even when Langmuir enhancement is disabled.
    forcing['iceFraction'] = zeros.assign_attrs(units='1')
    forcing['windSpeed10m'] = zeros.assign_attrs(units='m s-1')
    for name in [
        'latentHeatFlux',
        'sensibleHeatFlux',
        'shortWaveHeatFlux',
        'longWaveHeatFluxUp',
        'longWaveHeatFluxDown',
        'seaIceHeatFlux',
    ]:
        forcing[name] = zeros.assign_attrs(units='W m-2')
    for name in [
        'snowFlux',
        'rainFlux',
        'evaporationFlux',
        'seaIceFreshWaterFlux',
        'iceRunoffFlux',
        'riverRunoffFlux',
        'seaIceSalinityFlux',
    ]:
        forcing[name] = zeros.assign_attrs(units='kg m-2 s-1')
    return forcing


def _rescale_sphere_radius(ds_mesh, radius, logger):
    """
    Scale the positions, lengths and areas of a spherical MPAS mesh to a new
    sphere radius.  The database meshes use the older MPAS radius of
    6371.22 km, while Omega requires the radius from its physical constants.
    Angles, weights and ``gridSpacing`` (on the unit sphere) are unchanged.
    """
    old_radius = _sphere_radius(ds_mesh)
    if old_radius == radius:
        return ds_mesh
    logger.info(f'Rescaling the mesh from radius {old_radius} to {radius} m')
    scale = radius / old_radius
    lengths = ['dcEdge', 'dvEdge']
    for loc in ['Cell', 'Edge', 'Vertex']:
        lengths.extend([f'x{loc}', f'y{loc}', f'z{loc}'])
    areas = ['areaCell', 'areaTriangle', 'kiteAreasOnVertex']
    ds_mesh = ds_mesh.copy()
    for var in lengths:
        ds_mesh[var] = scale * ds_mesh[var]
    for var in areas:
        ds_mesh[var] = scale**2 * ds_mesh[var]
    ds_mesh.attrs['sphere_radius'] = radius
    return ds_mesh


def _sphere_radius(ds_mesh):
    """Return the sphere radius of a spherical MPAS mesh in m."""
    on_sphere = str(ds_mesh.attrs.get('on_a_sphere', 'NO')).strip().upper()
    if on_sphere != 'YES':
        raise ValueError('The SOMA base mesh must be on a sphere')
    radius = float(ds_mesh.attrs['sphere_radius'])
    if not np.isfinite(radius) or radius <= 1.0:
        raise ValueError('The mesh sphere radius must be in meters')
    return radius

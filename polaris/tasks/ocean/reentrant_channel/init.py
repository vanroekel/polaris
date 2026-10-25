import numpy as np
import xarray as xr
from mpas_tools.mesh.conversion import convert, cull
from mpas_tools.planar_hex import make_planar_hex_mesh

from polaris.constants import get_constant
from polaris.coriolis import _set_coriolis_fields, add_coriolis_to_dataset
from polaris.mesh.planar import compute_planar_hex_nx_ny
from polaris.ocean.model import OceanIOStep
from polaris.ocean.vertical import init_vertical_coord
from polaris.tasks.ocean.reentrant_channel.geometry import (
    continent_mask,
    dino_bathymetry,
    dino_wind_stress,
    planar_lon_lat,
    wrap,
)


class Init(OceanIOStep):
    """
    A step for creating a periodic planar mesh, with an optional continent
    that leaves only the channel band open across the seam, and an initial
    condition and forcing for reentrant channel tasks
    """

    def __init__(self, component, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        indir : str
            the directory the step is in, to which ``name`` will be appended
        """
        super().__init__(component=component, name='init', indir=indir)

    def setup(self):
        super().setup()
        self.add_output_files_for_ocean_model_input(
            horiz_mesh_filename='culled_mesh.nc',
            base_mesh_filename='base_mesh.nc',
            graph_filename='culled_graph.info',
        )
        self.add_output_file(filename='forcing.nc')

    def run(self):
        """
        Run this step of the task
        """
        config = self.config
        logger = self.logger
        section = config['reentrant_channel']
        radius = get_constant('mean_radius')

        resolution = section.getfloat('resolution')
        ref_lat = section.getfloat('ref_lat')
        lat_south = section.getfloat('lat_south')
        lat_north = section.getfloat('lat_north')
        channel_south = section.getfloat('channel_south')
        channel_north = section.getfloat('channel_north')

        lx, ly = get_domain_size(config)
        nx, ny = compute_planar_hex_nx_ny(lx, ly, resolution)
        dc = 1e3 * resolution

        ds_mesh = make_planar_hex_mesh(
            nx=nx, ny=ny, dc=dc, nonperiodic_x=False, nonperiodic_y=True
        )
        x_period = float(ds_mesh.attrs['x_period'])
        sector_width = np.rad2deg(
            x_period / (radius * np.cos(np.deg2rad(ref_lat)))
        )
        logger.info(
            f'nx = {nx}, ny = {ny}, x_period = {x_period:.1f} m, '
            f'sector width = {sector_width:.3f} deg'
        )

        # planar_hex culls the first and last rows to make the y walls, so
        # the southern wall is the first unculled row
        y_south = _first_wet_row_y(ds_mesh)

        if section.getboolean('continent'):
            continent_width = section.getfloat('continent_width')
            half_width = (
                0.5
                * radius
                * np.cos(np.deg2rad(ref_lat))
                * np.deg2rad(continent_width)
            )
            dx = wrap(ds_mesh.xCell.values, x_period)
            land = continent_mask(
                dx,
                ds_mesh.yCell.values,
                half_width,
                _y_of_lat(channel_south, lat_south, y_south, radius),
                _y_of_lat(channel_north, lat_south, y_south, radius),
                round_tips=section.getboolean('round_tips'),
            )
            # combine with (do not overwrite) the culled wall rows
            cull_cell = np.maximum(ds_mesh.cullCell.values, land.astype(int))
            ds_mesh['cullCell'] = ('nCells', cull_cell)
            logger.info(
                f'continent: {int(land.sum())} cells, '
                f'{continent_width} deg wide '
                f'({2e-3 * half_width:.1f} km, '
                f'{2 * half_width / dc:.1f} cells)'
            )

        self.write_model_dataset(ds_mesh, 'base_mesh.nc', config)

        ds_mesh = cull(ds_mesh, logger=logger)
        ds_mesh = convert(
            ds_mesh, graphInfoFileName='culled_graph.info', logger=logger
        )
        check_periodicity(ds_mesh, x_period, logger)

        lon_cell, lat_cell = planar_lon_lat(
            ds_mesh.xCell.drop_attrs(),
            ds_mesh.yCell.drop_attrs(),
            ref_lat,
            lat_south,
            y_south,
            radius,
        )

        if config.get('coriolis', 'type').strip() == 'planar_spherical':
            omega = get_constant('angular_velocity')
            f = []
            for loc in ['Cell', 'Edge', 'Vertex']:
                _, lat = planar_lon_lat(
                    ds_mesh[f'x{loc}'].drop_attrs(),
                    ds_mesh[f'y{loc}'].drop_attrs(),
                    ref_lat,
                    lat_south,
                    y_south,
                    radius,
                )
                f.append(2.0 * omega * np.sin(np.deg2rad(lat)))
            ds_mesh = _set_coriolis_fields(ds_mesh, *f)
        else:
            ds_mesh = add_coriolis_to_dataset(config, ds_mesh)

        self.write_horiz_mesh_dataset(ds_mesh, 'culled_mesh.nc', config)

        ds = ds_mesh.copy()

        bottom_depth = config.getfloat('vertical_grid', 'bottom_depth')
        bathymetry = section.get('bathymetry').strip()
        if bathymetry == 'flat':
            depth = bottom_depth * np.ones(ds.sizes['nCells'])
        elif bathymetry == 'dino':
            continent_width = 0.0
            if section.getboolean('continent'):
                continent_width = section.getfloat('continent_width')
            depth = dino_bathymetry(
                lon_cell.values,
                lat_cell.values,
                sector_width=sector_width,
                coast_west=0.5 * continent_width,
                coast_east=sector_width - 0.5 * continent_width,
                lat_south=lat_south,
                lat_north=lat_north,
                channel_south=channel_south,
                channel_north=channel_north,
                depth_max=bottom_depth,
                depth_min=section.getfloat('depth_min'),
                lon_length=section.getfloat('lon_length'),
                lat_length=section.getfloat('lat_length'),
                taper_dist=section.getfloat('taper_dist'),
                sill=section.getboolean('sill'),
                sill_depth=section.getfloat('sill_depth'),
                sill_radius=section.getfloat('sill_radius'),
                sill_width=section.getfloat('sill_width'),
            )
        else:
            raise ValueError(f'Unexpected bathymetry type {bathymetry}')
        logger.info(
            f'bottom depth: min {depth.min():.1f} m, max {depth.max():.1f} m'
        )

        ds['bottomDepth'] = ('nCells', depth)
        ds['ssh'] = xr.zeros_like(ds.xCell).drop_attrs()
        init_vertical_coord(config, ds)

        cell_field = xr.ones_like(ds.xCell).drop_attrs()
        cell_field, _ = xr.broadcast(cell_field, ds.refBottomDepth)
        ds['temperature'] = 10.0 * cell_field.expand_dims(dim='Time', axis=0)
        ds['salinity'] = 35.0 * cell_field.expand_dims(dim='Time', axis=0)
        # temperature and salinity must be set before this call:
        # write_vert_coord_dataset converts restingThickness to
        # RefPseudoThickness via pseudothickness_from_ds, which requires T/S
        self.write_vert_coord_dataset(ds, 'vert_coord.nc', config)

        u = section.getfloat('initial_zonal_velocity')
        normal_velocity = u * np.cos(ds_mesh.angleEdge.drop_attrs())
        normal_velocity, _ = xr.broadcast(normal_velocity, ds.refBottomDepth)
        normal_velocity = normal_velocity.transpose('nEdges', 'nVertLevels')
        ds['normalVelocity'] = normal_velocity.expand_dims(dim='Time', axis=0)

        wind = section.get('wind').strip()
        wind_stress = section.getfloat('wind_stress')
        if wind == 'none':
            tau = np.zeros(ds.sizes['nCells'])
        elif wind == 'constant':
            tau = wind_stress * np.ones(ds.sizes['nCells'])
        elif wind == 'dino':
            tau = dino_wind_stress(lat_cell.values, scale=wind_stress)
        else:
            raise ValueError(f'Unexpected wind type {wind}')

        ds_forcing = xr.Dataset()
        ds_forcing['windStressZonal'] = (
            ('Time', 'nCells'),
            tau[np.newaxis, :],
        )
        ds_forcing['windStressMeridional'] = (
            ('Time', 'nCells'),
            np.zeros((1, ds.sizes['nCells'])),
        )
        self.write_model_dataset(ds_forcing, 'forcing.nc', config)

        self.write_initial_state_dataset(ds, 'init.nc', config)

        # the attributes must survive the round trip through the file
        ds_check = xr.open_dataset('culled_mesh.nc')
        check_periodicity(ds_check, x_period, logger)


def get_domain_size(config):
    """
    Get the nominal size of the planar domain in km

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        The config options

    Returns
    -------
    lx, ly : float
        The nominal zonal and meridional extent of the domain (km)
    """
    section = config['reentrant_channel']
    radius = get_constant('mean_radius')
    ref_lat = section.getfloat('ref_lat')
    sector_width = section.getfloat('sector_width')
    lat_south = section.getfloat('lat_south')
    lat_north = section.getfloat('lat_north')
    lx = 1e-3 * radius * np.cos(np.deg2rad(ref_lat)) * np.deg2rad(sector_width)
    ly = 1e-3 * radius * np.deg2rad(lat_north - lat_south)
    return lx, ly


def check_periodicity(ds_mesh, x_period, logger):
    """
    Raise an error if the mesh is not x-periodic with the expected period.
    MPAS-Ocean only warns (and carries on) if these attributes are missing,
    which silently breaks the periodic seam.
    """
    is_periodic = str(ds_mesh.attrs.get('is_periodic', 'NO')).strip()
    on_a_sphere = str(ds_mesh.attrs.get('on_a_sphere', 'NO')).strip()
    file_x_period = float(ds_mesh.attrs.get('x_period', 0.0))
    file_y_period = float(ds_mesh.attrs.get('y_period', 0.0))
    if on_a_sphere != 'NO' or is_periodic != 'YES':
        raise ValueError(
            f'Mesh is not a periodic planar mesh: on_a_sphere = '
            f'{on_a_sphere}, is_periodic = {is_periodic}'
        )
    if not np.isclose(file_x_period, x_period) or file_y_period != 0.0:
        raise ValueError(
            f'Unexpected periods: x_period = {file_x_period} (expected '
            f'{x_period}), y_period = {file_y_period} (expected 0)'
        )
    logger.info(
        f'periodicity ok: is_periodic = {is_periodic}, '
        f'x_period = {file_x_period}, y_period = {file_y_period}'
    )


def _y_of_lat(lat, lat_south, y_south, radius):
    """
    The planar y coordinate (m) of a latitude (degrees)
    """
    return y_south + radius * np.deg2rad(lat - lat_south)


def _first_wet_row_y(ds_mesh):
    """
    The y coordinate of the first row of cells not culled by planar_hex
    """
    y_cell = ds_mesh.yCell.values
    keep = ds_mesh.cullCell.values == 0
    return float(y_cell[keep].min())

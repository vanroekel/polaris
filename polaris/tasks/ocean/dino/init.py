import numpy as np
import xarray as xr
from mpas_tools.io import write_netcdf
from mpas_tools.mesh.conversion import cull
from mpas_tools.mesh.creation.sort_mesh import sort_mesh

from polaris.constants import get_constant
from polaris.coriolis import add_coriolis_to_dataset
from polaris.model_step import make_graph_file
from polaris.ocean.model import OceanIOStep
from polaris.ocean.vertical import init_vertical_coord
from polaris.tasks.ocean.reentrant_channel.geometry import (
    continent_mask,
    dino_bathymetry,
    dino_initial_ts,
    dino_restoring_salinity,
    dino_restoring_temperature,
    dino_shortwave_annual_mean,
    dino_wind_stress,
    wrap,
)


class Init(OceanIOStep):
    """
    A step for culling a global base mesh to the DINO-like land/sea layout
    and creating the initial condition and annual-mean forcing

    Attributes
    ----------
    base_mesh : polaris.Step
        The shared step that creates the global base mesh
    """

    def __init__(self, component, base_mesh, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        base_mesh : polaris.Step
            The shared step that creates the global base mesh

        indir : str
            the directory the step is in, to which ``name`` will be appended
        """
        super().__init__(component=component, name='init', indir=indir)
        self.base_mesh = base_mesh
        self.add_input_file(
            filename='base_mesh.nc',
            work_dir_target=f'{base_mesh.path}/base_mesh.nc',
        )

    def setup(self):
        super().setup()
        self.add_output_files_for_ocean_model_input(
            horiz_mesh_filename='culled_mesh.nc',
            graph_filename='culled_graph.info',
        )
        self.add_output_file(filename='forcing.nc')

    def run(self):
        """
        Run this step of the task
        """
        config = self.config
        logger = self.logger
        section = config['dino']
        layout = get_layout(config)

        ds_base = xr.open_dataset('base_mesh.nc')
        lon = np.rad2deg(ds_base.lonCell.values)
        lat = np.rad2deg(ds_base.latCell.values)
        land = dino_land_mask(config, lon, lat)
        logger.info(
            f'layout {section.get("layout")}: sector width '
            f'{layout["sector_width"]:.3f} deg, continent width '
            f'{layout["continent_width"]:.3f} deg; culling '
            f'{int(land.sum())} of {land.size} cells'
        )

        ds_mask = xr.Dataset()
        ds_mask['regionCellMasks'] = (
            ('nCells', 'nRegions'),
            land.astype(np.int32)[:, np.newaxis],
        )
        ds_mesh = cull(ds_base, dsMask=ds_mask, logger=logger, dir='.')
        ds_mesh = sort_mesh(ds_mesh)
        write_netcdf(ds_mesh, 'sorted_mesh.nc')
        make_graph_file(
            mesh_filename='sorted_mesh.nc', graph_filename='culled_graph.info'
        )

        ds_mesh = add_coriolis_to_dataset(config, ds_mesh)
        self.write_horiz_mesh_dataset(ds_mesh, 'culled_mesh.nc', config)

        ds = ds_mesh.copy()
        lon_cell = np.rad2deg(ds_mesh.lonCell.values)
        lat_cell = np.rad2deg(ds_mesh.latCell.values)

        bottom_depth = config.getfloat('vertical_grid', 'bottom_depth')
        depth = dino_bathymetry(
            lon_cell,
            lat_cell,
            sector_width=layout['sector_width'],
            coast_west=0.5 * layout['continent_width'],
            coast_east=layout['sector_width']
            - 0.5 * layout['continent_width'],
            lat_south=section.getfloat('lat_south'),
            lat_north=section.getfloat('lat_north'),
            channel_south=section.getfloat('channel_south'),
            channel_north=section.getfloat('channel_north'),
            depth_max=bottom_depth,
            depth_min=section.getfloat('depth_min'),
            lon_length=section.getfloat('lon_length'),
            lat_length=section.getfloat('lat_length'),
            taper_dist=section.getfloat('taper_dist'),
            sill=section.getboolean('sill'),
            sill_depth=section.getfloat('sill_depth'),
            sill_radius=section.getfloat('sill_radius'),
            sill_width=section.getfloat('sill_width'),
            ring_lon=0.5 * layout['continent_width'],
            ring_spacing=layout['ring_spacing'],
        )
        logger.info(
            f'bottom depth: min {depth.min():.1f} m, max {depth.max():.1f} m'
        )

        ds['bottomDepth'] = ('nCells', depth)
        ds['ssh'] = xr.zeros_like(ds.xCell).drop_attrs()
        init_vertical_coord(config, ds)

        # refZMid is an elevation (negative below the surface), despite
        # some docstrings calling it a positive-down depth
        ref_depth = -ds.refZMid
        n_wet = int(ds.maxLevelCell.max().values)
        wet_depths = ref_depth.values[:n_wet]
        ref_depth, lat_2d = xr.broadcast(
            ref_depth, xr.DataArray(lat_cell, dims='nCells')
        )
        ref_depth = ref_depth.transpose('nCells', 'nVertLevels')
        lat_2d = lat_2d.transpose('nCells', 'nVertLevels')
        temperature, salinity = dino_initial_ts(
            ref_depth.values,
            lat_2d.values,
            wet_depths,
            lat_max=section.getfloat('lat_north'),
        )
        dims = ('Time', 'nCells', 'nVertLevels')
        ds['temperature'] = (dims, temperature[np.newaxis, :, :])
        ds['salinity'] = (dims, salinity[np.newaxis, :, :])
        # temperature and salinity must be set before this call:
        # write_vert_coord_dataset converts restingThickness to
        # RefPseudoThickness via pseudothickness_from_ds, which requires T/S
        self.write_vert_coord_dataset(ds, 'vert_coord.nc', config)

        normal_velocity = xr.zeros_like(ds_mesh.angleEdge.drop_attrs())
        normal_velocity, _ = xr.broadcast(normal_velocity, ds.refBottomDepth)
        normal_velocity = normal_velocity.transpose('nEdges', 'nVertLevels')
        ds['normalVelocity'] = normal_velocity.expand_dims(dim='Time', axis=0)

        self.write_initial_state_dataset(ds, 'init.nc', config)

        ds_forcing = _make_forcing(config, lat_cell)
        self.write_model_dataset(ds_forcing, 'forcing.nc', config)


def get_layout(config):
    """
    Get the zonal layout of sectors, continents and rings in degrees of
    longitude

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        The config options

    Returns
    -------
    layout : dict
        ``sector_width``, ``continent_width`` and ``ring_spacing`` (degrees)
    """
    section = config['dino']
    layout = section.get('layout').strip()
    if layout == 'all_land':
        sector_width = 360.0
        continent_width = sector_width - section.getfloat('basin_width')
        ring_spacing = sector_width / section.getint('n_rings')
    elif layout == 'sectors':
        sector_width = 360.0 / section.getint('n_sectors')
        continent_width = section.getfloat('continent_width')
        ring_spacing = sector_width
    else:
        raise ValueError(f'Unexpected layout {layout}')
    return dict(
        sector_width=sector_width,
        continent_width=continent_width,
        ring_spacing=ring_spacing,
    )


def dino_land_mask(config, lon, lat):
    """
    A mask that is True on land: poleward of the domain walls and on the
    continent centred on each sector's seam (longitude 0 modulo the sector
    width), which is open only across the reentrant channel

    Parameters
    ----------
    config : polaris.config.PolarisConfigParser
        The config options

    lon, lat : numpy.ndarray
        Longitude and latitude (degrees)

    Returns
    -------
    land : numpy.ndarray
        A boolean mask that is True on land
    """
    section = config['dino']
    layout = get_layout(config)
    # measure longitude in degrees of arc at the reference latitude, so the
    # rounded tips are (nearly) circular there
    scale = np.cos(np.deg2rad(section.getfloat('ref_lat')))
    dx = scale * wrap(lon, layout['sector_width'])
    half_width = 0.5 * scale * layout['continent_width']
    land = continent_mask(
        dx,
        lat,
        half_width,
        section.getfloat('channel_south'),
        section.getfloat('channel_north'),
        round_tips=True,
        tip_radius=section.getfloat('tip_radius'),
    )
    land |= lat < section.getfloat('lat_south')
    land |= lat > section.getfloat('lat_north')
    return land


def _make_forcing(config, lat):
    """
    The annual-mean DINO forcing: zonal wind stress, surface restoring of
    temperature and salinity and, optionally, penetrating shortwave balanced
    by a sensible heat flux of the opposite sign
    """
    section = config['dino']
    rho0 = get_constant('seawater_density_reference')
    cp = get_constant('seawater_specific_heat_capacity_reference')
    lat_south = section.getfloat('lat_south')
    lat_north = section.getfloat('lat_north')
    n_cells = len(lat)

    tau = dino_wind_stress(lat, scale=section.getfloat('wind_stress_factor'))
    t_star = dino_restoring_temperature(
        lat, lat_south=lat_south, lat_north=lat_north
    )
    s_star = dino_restoring_salinity(
        lat, lat_south=lat_south, lat_north=lat_north
    )
    # DINO's flux = coefficient * (surface value - target), as an equivalent
    # piston velocity (m s^-1)
    t_piston = section.getfloat('heat_restoring') / (rho0 * cp)
    s_piston = section.getfloat('salt_restoring') / rho0

    def cell_field(values):
        return (('Time', 'nCells'), np.asarray(values)[np.newaxis, :])

    ds = xr.Dataset()
    ds['windStressZonal'] = cell_field(tau)
    ds['windStressMeridional'] = cell_field(np.zeros(n_cells))
    ds['temperatureSurfaceRestoringValue'] = cell_field(t_star)
    ds['salinitySurfaceRestoringValue'] = cell_field(s_star)
    ds['temperaturePistonVelocity'] = cell_field(t_piston * np.ones(n_cells))
    ds['salinityPistonVelocity'] = cell_field(s_piston * np.ones(n_cells))
    if section.getboolean('shortwave'):
        q_sw = dino_shortwave_annual_mean(lat)
    else:
        q_sw = np.zeros(n_cells)
    ds['shortWaveHeatFlux'] = cell_field(q_sw)
    ds['sensibleHeatFlux'] = cell_field(-q_sw)
    return ds

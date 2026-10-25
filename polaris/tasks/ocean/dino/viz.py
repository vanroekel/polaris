import cmocean  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from polaris.ocean.model import OceanIOStep
from polaris.tasks.ocean.dino.init import get_layout
from polaris.tasks.ocean.reentrant_channel.geometry import wrap


class Viz(OceanIOStep):
    """
    A step for analyzing and plotting DINO-like runs.

    Diagnostics use ``normalVelocity`` on edges and ``kineticEnergyCell``
    rather than the reconstructed zonal and meridional velocities.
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
        super().__init__(component=component, name='viz', indir=indir)
        self.add_input_file(
            filename='mesh.nc', target='../init/culled_mesh.nc'
        )
        self.add_input_file(filename='init.nc', target='../init/init.nc')
        self.add_input_file(
            filename='output.nc', target='../forward/output.nc'
        )
        self.add_output_file('summary.txt')

    def run(self):
        """
        Run this step of the task
        """
        config = self.config
        logger = self.logger
        section = config['dino']

        ds_mesh = self.open_model_dataset('mesh.nc', config)
        ds_init = self.open_model_dataset('init.nc', config)
        ds_out = self.open_model_dataset('output.nc', config)

        days = ds_out.daysSinceStartOfSim.values
        if np.issubdtype(days.dtype, np.timedelta64):
            days = days / np.timedelta64(1, 'D')

        lon = np.rad2deg(ds_mesh.lonCell.values)
        lat = np.rad2deg(ds_mesh.latCell.values)

        transport = _channel_transport(ds_mesh, ds_out, lon)
        speed = np.sqrt(2.0 * ds_out.kineticEnergyCell.max('nVertLevels'))
        max_speed = speed.max('nCells').values
        i_max = int(speed.isel(Time=-1).argmax('nCells').values)

        lines = [
            f'final time: {days[-1]:.2f} days',
            f'channel transport at the seam (Sv): initial '
            f'{transport[0]:.3f}, final {transport[-1]:.3f}',
            f'max speed (m/s): initial {max_speed[0]:.4f}, '
            f'final {max_speed[-1]:.4f}, max over run {max_speed.max():.4f}',
            f'location of final max speed: lon {lon[i_max]:.2f}, '
            f'lat {lat[i_max]:.2f}',
            _tip_distance_line(config, lon[i_max], lat[i_max]),
        ]
        ds_final = ds_out.isel(Time=-1)
        for var in ['temperature', 'salinity']:
            surface = ds_final[var].isel(nVertLevels=0).values
            lines.append(
                f'final surface {var}: min {surface.min():.3f}, '
                f'max {surface.max():.3f}'
            )

        with open('summary.txt', 'w') as f:
            f.write('\n'.join(lines) + '\n')
        for line in lines:
            logger.info(line)

        _plot_time_series(days, transport, max_speed)

        lat_south = section.getfloat('lat_south')
        lat_north = section.getfloat('lat_north')
        _plot_map(
            lon,
            lat,
            speed.isel(Time=-1).values,
            'speed_final.png',
            'max speed over depth (m/s)',
            'cmo.speed',
            (lat_south, lat_north),
        )
        _plot_map(
            lon,
            lat,
            ds_final.temperature.isel(nVertLevels=0).values,
            'sst_final.png',
            'surface temperature (degC)',
            'cmo.thermal',
            (lat_south, lat_north),
        )
        _plot_map(
            lon,
            lat,
            ds_init.bottomDepth.values,
            'bottom_depth.png',
            'bottom depth (m)',
            'cmo.deep',
            (lat_south, lat_north),
        )


def _channel_transport(ds_mesh, ds_out, lon):
    """
    The eastward volume transport (Sv) through the zig-zag of edges whose
    two cells lie on either side of longitude 0.  The seam is the middle of
    a continent, so this cut crosses only the reentrant channel.
    """
    cells_on_edge = ds_mesh.cellsOnEdge.values - 1
    c1 = cells_on_edge[:, 0]
    c2 = cells_on_edge[:, 1]
    inner = c2 >= 0
    c2 = np.where(inner, c2, c1)

    dlon1 = wrap(lon[c1], 360.0)
    dlon2 = wrap(lon[c2], 360.0)
    # the edge normal points from cell 1 to cell 2
    eastward = inner & (dlon1 < 0.0) & (dlon2 >= 0.0) & (dlon2 - dlon1 < 180.0)
    westward = inner & (dlon2 < 0.0) & (dlon1 >= 0.0) & (dlon1 - dlon2 < 180.0)
    sign = np.where(eastward, 1.0, 0.0) - np.where(westward, 1.0, 0.0)
    weight = sign * ds_mesh.dvEdge.values

    # levels below the bathymetry are NaN
    h = np.nan_to_num(ds_out.layerThickness.values)
    u = np.nan_to_num(ds_out.normalVelocity.values)
    h_edge = 0.5 * (h[:, c1, :] + h[:, c2, :])
    flux = np.sum(u * h_edge * weight[np.newaxis, :, np.newaxis], axis=(1, 2))
    return 1e-6 * flux


def _tip_distance_line(config, lon, lat):
    """
    A summary line with the distance (degrees of arc at the reference
    latitude) of a point from the nearest continent-tip corner
    """
    section = config['dino']
    layout = get_layout(config)
    scale = np.cos(np.deg2rad(section.getfloat('ref_lat')))
    half_width = 0.5 * layout['continent_width']
    dlon = np.abs(wrap(lon, layout['sector_width'])) - half_width
    distances = [
        np.sqrt((scale * dlon) ** 2 + (lat - section.getfloat(tip)) ** 2)
        for tip in ['channel_south', 'channel_north']
    ]
    return (
        f'distance of final max speed from nearest continent-tip corner: '
        f'{min(distances):.2f} deg'
    )


def _plot_time_series(days, transport, max_speed):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    axes[0].plot(days, transport)
    axes[0].set_ylabel('channel transport (Sv)')
    axes[1].plot(days, max_speed)
    axes[1].set_ylabel('max speed (m/s)')
    axes[1].set_xlabel('time (days)')
    for ax in axes:
        ax.grid(True)
    fig.tight_layout()
    fig.savefig('time_series.png', dpi=150)
    plt.close(fig)


def _plot_map(lon, lat, field, filename, label, cmap, lat_range):
    fig, ax = plt.subplots(figsize=(12, 5))
    sc = ax.scatter(
        wrap(lon, 360.0), lat, c=field, s=2, cmap=cmap, linewidths=0
    )
    fig.colorbar(sc, ax=ax, label=label)
    ax.set_xlim(-180.0, 180.0)
    ax.set_ylim(lat_range[0] - 2.0, lat_range[1] + 2.0)
    ax.set_xlabel('longitude relative to the seam (deg)')
    ax.set_ylabel('latitude (deg)')
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)

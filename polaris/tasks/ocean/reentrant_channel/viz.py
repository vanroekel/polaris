import cmocean  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np

from polaris.constants import get_constant
from polaris.ocean.model import OceanIOStep
from polaris.tasks.ocean.reentrant_channel.geometry import wrap
from polaris.viz import plot_horiz_field


class Viz(OceanIOStep):
    """
    A step for analyzing and plotting reentrant channel runs.

    Diagnostics are computed from ``normalVelocity`` on edges and
    ``kineticEnergyCell`` rather than the reconstructed
    ``velocityZonal``, which is a diagnostic RBF product that can be
    misleading near boundaries.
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
        self.add_vert_coord_input_file(target='../init/vert_coord.nc')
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
        section = config['reentrant_channel']

        ds_mesh = self.open_model_dataset('mesh.nc', config)
        ds_init = self.open_model_dataset('init.nc', config)
        ds_vert_coord = self.open_vert_coord_dataset(ds_init)
        ds_out = self.open_model_dataset('output.nc', config)

        x_period = float(ds_mesh.attrs['x_period'])
        days = ds_out.daysSinceStartOfSim.values
        if np.issubdtype(days.dtype, np.timedelta64):
            days = days / np.timedelta64(1, 'D')

        transport = _zonal_transport(ds_mesh, ds_out, x_period)
        speed = np.sqrt(2.0 * ds_out.kineticEnergyCell.max('nVertLevels'))
        max_speed = speed.max('nCells').values
        i_max = int(speed.isel(Time=-1).argmax('nCells').values)
        x_max = float(ds_mesh.xCell[i_max])
        y_max = float(ds_mesh.yCell[i_max])
        dx_seam = 1e-3 * float(wrap(x_max, x_period))

        lines = [
            f'final time: {days[-1]:.2f} days',
            f'zonal transport (Sv): initial {transport[0]:.3f}, '
            f'final {transport[-1]:.3f}',
            f'max speed (m/s): initial {max_speed[0]:.4f}, '
            f'final {max_speed[-1]:.4f}, max over run {max_speed.max():.4f}',
            f'location of final max speed: x - seam = {dx_seam:.1f} km, '
            f'y = {1e-3 * y_max:.1f} km',
        ]

        if section.getboolean('continent'):
            lines.append(_tip_distance_line(config, ds_mesh, x_max, y_max))

        max_change = section.getfloat('max_velocity_change')
        du = np.abs(
            ds_out.normalVelocity.isel(Time=-1)
            - ds_out.normalVelocity.isel(Time=0)
        ).max()
        du = float(du.values)
        lines.append(f'max |normalVelocity(t) - normalVelocity(0)| = {du:.3e}')

        with open('summary.txt', 'w') as f:
            f.write('\n'.join(lines) + '\n')
        for line in lines:
            logger.info(line)

        _plot_time_series(days, transport, max_speed)

        cell_mask = ds_vert_coord.maxLevelCell >= 1
        vertex_mask = ds_mesh.boundaryVertex == 0
        ds_final = ds_out.isel(Time=-1, nVertLevels=0)
        plot_horiz_field(
            ds_mesh,
            speed.isel(Time=-1),
            'speed_final.png',
            vmin=0.0,
            vmax=float(max_speed[-1]),
            cmap='cmo.speed',
            field_mask=cell_mask,
        )
        vort_max = float(np.abs(ds_final.relativeVorticity).max().values)
        plot_horiz_field(
            ds_mesh,
            ds_final['relativeVorticity'],
            'relative_vorticity_final.png',
            vmin=-vort_max,
            vmax=vort_max,
            cmap='cmo.balance',
            field_mask=vertex_mask,
        )
        plot_horiz_field(
            ds_mesh,
            ds_init['bottomDepth'],
            'bottom_depth.png',
            cmap='cmo.deep',
            field_mask=cell_mask,
        )

        if 0.0 <= max_change < du:
            raise ValueError(
                f'Normal velocity changed by {du:.3e} m/s, more than the '
                f'allowed {max_change:.3e} m/s.  The periodic seam or mesh '
                f'is not handled correctly.'
            )


def _zonal_transport(ds_mesh, ds_out, x_period):
    """
    The eastward volume transport (Sv) across the periodic seam: the
    discrete flux through the zig-zag of edges whose two cells lie on either
    side of x = 0.  With a continent centred on the seam, this cut crosses
    only the channel, so it is the exact channel transport at every time.
    """
    cells_on_edge = ds_mesh.cellsOnEdge.values - 1
    c1 = cells_on_edge[:, 0]
    c2 = cells_on_edge[:, 1]
    inner = c2 >= 0
    c2 = np.where(inner, c2, c1)

    dx1 = wrap(ds_mesh.xCell.values[c1], x_period)
    dx2 = wrap(ds_mesh.xCell.values[c2], x_period)
    # the edge normal points from cell 1 to cell 2
    eastward = (
        inner & (dx1 < 0.0) & (dx2 >= 0.0) & (dx2 - dx1 < 0.5 * x_period)
    )
    westward = (
        inner & (dx2 < 0.0) & (dx1 >= 0.0) & (dx1 - dx2 < 0.5 * x_period)
    )
    sign = np.where(eastward, 1.0, 0.0) - np.where(westward, 1.0, 0.0)
    weight = sign * ds_mesh.dvEdge.values

    h = ds_out.layerThickness.values
    u = ds_out.normalVelocity.values
    h_edge = 0.5 * (h[:, c1, :] + h[:, c2, :])
    flux = np.sum(u * h_edge * weight[np.newaxis, :, np.newaxis], axis=(1, 2))
    return 1e-6 * flux


def _tip_distance_line(config, ds_mesh, x_max, y_max):
    """
    A summary line with the distance of the maximum speed from the nearest
    continent tip
    """
    section = config['reentrant_channel']
    radius = get_constant('mean_radius')
    lat_south = section.getfloat('lat_south')
    y_cell = ds_mesh.yCell.values
    # the southern wall is the first row of cells in the culled mesh
    y_south = float(y_cell.min())
    x_period = float(ds_mesh.attrs['x_period'])
    dx = wrap(x_max, x_period)
    distances = []
    for lat in [
        section.getfloat('channel_south'),
        section.getfloat('channel_north'),
    ]:
        y_tip = y_south + radius * np.deg2rad(lat - lat_south)
        distances.append(np.sqrt(dx**2 + (y_max - y_tip) ** 2))
    resolution = 1e3 * section.getfloat('resolution')
    distance = min(distances)
    return (
        f'distance of final max speed from nearest continent tip: '
        f'{1e-3 * distance:.1f} km ({distance / resolution:.1f} cells)'
    )


def _plot_time_series(days, transport, max_speed):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    axes[0].plot(days, transport)
    axes[0].set_ylabel('zonal transport (Sv)')
    axes[1].plot(days, max_speed)
    axes[1].set_ylabel('max speed (m/s)')
    axes[1].set_xlabel('time (days)')
    for ax in axes:
        ax.grid(True)
    fig.tight_layout()
    fig.savefig('time_series.png', dpi=150)
    plt.close(fig)

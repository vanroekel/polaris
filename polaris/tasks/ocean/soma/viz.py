import cmocean  # noqa: F401
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from polaris.ocean.model import OceanIOStep
from polaris.viz import mplstyle_context


class Viz(OceanIOStep):
    """
    A step for plotting the final state of a long SOMA run: surface maps, a
    meridional temperature section through the basin center and the time
    series of the basin-mean kinetic energy
    """

    def __init__(self, component, init, forward, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step

        forward : polaris.tasks.ocean.soma.forward.Forward
            The forward step whose output is plotted

        indir : str
            The directory the step is in, to which ``name`` will be appended
        """
        super().__init__(component=component, name='viz', indir=indir)
        self.init_step = init
        self.forward_step = forward
        for filename in [
            'final_sst.png',
            'final_ssh.png',
            'final_surface_speed.png',
            'final_temperature_section.png',
            'kinetic_energy.png',
        ]:
            self.add_output_file(filename)

    def setup(self):
        super().setup()
        init = self.init_step
        mesh_filename = self.get_horiz_mesh_filename()
        self.add_input_file(
            filename='mesh.nc',
            work_dir_target=f'{init.path}/{mesh_filename}',
        )
        self.add_input_file(
            filename='output.nc',
            work_dir_target=f'{self.forward_step.path}/output.nc',
        )

    def run(self):
        """
        Make the plots
        """
        with mplstyle_context():
            self._plot()

    def _plot(self):
        with self.open_model_dataset('mesh.nc') as ds:
            mesh = ds.load()
        output = self.open_model_dataset('output.nc', decode_times=False)
        time_name = 'time' if 'time' in output else 'Time'
        days = output[time_name].values / 86400.0
        final = output.isel(Time=-1)
        title_day = f'day {days[-1]:.0f}'

        lon = np.rad2deg(mesh.lonCell.values)
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        lat = np.rad2deg(mesh.latCell.values)
        triangulation = mtri.Triangulation(lon, lat)
        # drop triangles that bridge the coast (longer than a few cells)
        spacing = np.sqrt(np.median(mesh.areaCell.values)) / 111.0e3
        edges = triangulation.triangles
        tri_lon = lon[edges]
        tri_lat = lat[edges]
        extent = np.maximum(np.ptp(tri_lon, axis=1), np.ptp(tri_lat, axis=1))
        triangulation.set_mask(extent > 4.0 * spacing)

        temperature = final.temperature.values
        _map(
            triangulation,
            temperature[:, 0],
            'cmo.thermal',
            r'SST ($^\circ$C)',
            f'Sea surface temperature, {title_day}',
            'final_sst.png',
        )
        ssh = final.ssh.values
        bound = np.abs(ssh).max()
        _map(
            triangulation,
            ssh,
            'cmo.balance',
            'SSH (m)',
            f'Sea surface height, {title_day}',
            'final_ssh.png',
            vmin=-bound,
            vmax=bound,
        )
        speed = np.sqrt(2.0 * final.kineticEnergyCell.values[:, 0])
        _map(
            triangulation,
            speed,
            'cmo.speed',
            r'speed (m s$^{-1}$)',
            f'Surface speed, {title_day}',
            'final_surface_speed.png',
            vmin=0.0,
        )

        _section(mesh, lon, lat, final, title_day)

        area = mesh.areaCell.values
        # geometric layer thickness from the interface heights (z decreases
        # downward); NaN below the sea floor
        z_interface = output.GeomZInterface.values
        thickness = z_interface[..., :-1] - z_interface[..., 1:]
        ke = output.kineticEnergyCell.values
        mean_ke = np.nansum(ke * thickness * area[None, :, None], axis=(1, 2))
        volume = np.nansum(thickness * area[None, :, None], axis=(1, 2))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(days, mean_ke / volume)
        ax.set_xlabel('time (days)')
        ax.set_ylabel(r'mean KE (m$^2$ s$^{-2}$)')
        ax.set_title('Basin-mean kinetic energy per unit mass')
        fig.savefig('kinetic_energy.png', bbox_inches='tight')
        plt.close(fig)


def _map(triangulation, values, cmap, label, title, filename, **kwargs):
    """Plot a field on cells as a filled map in longitude and latitude."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    image = ax.tripcolor(
        triangulation, values, shading='gouraud', cmap=cmap, **kwargs
    )
    ax.set_aspect(1.0 / np.cos(np.deg2rad(35.0)))
    ax.set_xlabel(r'longitude ($^\circ$E)')
    ax.set_ylabel(r'latitude ($^\circ$N)')
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    fig.savefig(filename, bbox_inches='tight')
    plt.close(fig)


def _section(mesh, lon, lat, final, title_day):
    """Plot temperature against latitude and depth near the center lon."""
    spacing = np.sqrt(np.median(mesh.areaCell.values)) / 111.0e3
    center_lon = 0.5 * (lon.min() + lon.max())
    # avoid a title of -0.0 for a center within rounding of zero
    center_lon = round(float(center_lon), 1) + 0.0
    cells = np.where(np.abs(lon - center_lon) < 0.6 * spacing)[0]
    cells = cells[np.argsort(lat[cells])]
    z_mid = final.zMid.values[cells, :]
    temperature = final.temperature.values[cells, :]
    lat_2d = np.broadcast_to(lat[cells, None], z_mid.shape)
    valid = np.isfinite(temperature) & np.isfinite(z_mid)

    fig, ax = plt.subplots(figsize=(7, 4))
    image = ax.tricontourf(
        lat_2d[valid], z_mid[valid], temperature[valid], 30, cmap='cmo.thermal'
    )
    ax.set_xlabel(r'latitude ($^\circ$N)')
    ax.set_ylabel('z (m)')
    ax.set_title(
        f'Temperature at {center_lon:.1f}' + r'$^\circ$E' + f', {title_day}'
    )
    fig.colorbar(image, ax=ax, label=r'$^\circ$C')
    fig.savefig('final_temperature_section.png', bbox_inches='tight')
    plt.close(fig)

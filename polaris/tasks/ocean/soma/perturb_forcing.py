import numpy as np
import xarray as xr

from polaris.ocean.model import OceanIOStep

# The perturbed forcing cases of the adjoint_fd tasks: the perturbation
# direction and the sign of the epsilon-sized step along it
CASES = {
    'base': (None, 0.0),
    'scale_plus': ('scale', 1.0),
    'scale_minus': ('scale', -1.0),
    'bump_plus': ('bump', 1.0),
    'bump_minus': ('bump', -1.0),
}


class PerturbForcing(OceanIOStep):
    """
    A step for writing the forcing files of the adjoint_fd tasks: the SOMA
    wind stress and its perturbations along two directions, ``scale``
    (the wind stress itself, so the perturbed runs have the wind scaled by
    1 +/- epsilon) and ``bump`` (a Gaussian bump in zonal wind stress)

    The directions are also written to ``perturbation_directions.nc``, so
    an adjoint gradient can be projected onto them.
    """

    def __init__(self, component, init, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step

        indir : str
            The directory the step is in, to which ``name`` will be appended
        """
        super().__init__(
            component=component, name='perturb_forcing', indir=indir
        )
        self.init_step = init
        for case in CASES:
            self.add_output_file(filename=f'forcing_{case}.nc')
        self.add_output_file(filename='perturbation_directions.nc')

    def setup(self):
        super().setup()
        init = self.init_step
        self.add_input_file(
            filename='mesh.nc',
            work_dir_target=f'{init.path}/{self.get_horiz_mesh_filename()}',
        )
        self.add_input_file(
            filename='forcing_init.nc',
            work_dir_target=f'{init.path}/{self.get_forcing_filename()}',
        )

    def run(self):
        """
        Write the forcing files and the perturbation directions
        """
        config = self.config
        section = config['soma_adjoint_fd']
        epsilon = section.getfloat('epsilon')
        with self.open_model_dataset('mesh.nc') as ds_mesh:
            lat = ds_mesh.latCell.values
            lon = ds_mesh.lonCell.values
            radius = ds_mesh.attrs['sphere_radius']
        with self.open_model_dataset('forcing_init.nc') as ds_forcing:
            forcing = ds_forcing.load()

        zonal = forcing.windStressZonal
        meridional = forcing.windStressMeridional
        bump = np.max(np.abs(zonal.values)) * _gaussian(
            lat,
            lon,
            np.deg2rad(section.getfloat('bump_center_latitude')),
            np.deg2rad(section.getfloat('bump_center_longitude')),
            section.getfloat('bump_radius'),
            radius,
        )
        bump = xr.zeros_like(zonal) + bump
        directions = {
            'scale': (zonal, meridional),
            'bump': (bump, xr.zeros_like(meridional)),
        }
        self.logger.info(
            f'bump peak {float(bump.max()):g} N m-2 at '
            f'({section.getfloat("bump_center_latitude")}, '
            f'{section.getfloat("bump_center_longitude")}); '
            f'cells above 1% of the peak: '
            f'{int((bump > 0.01 * bump.max()).sum())}'
        )

        for case, (direction, sign) in CASES.items():
            ds = forcing.copy()
            if direction is not None:
                d_zonal, d_meridional = directions[direction]
                ds['windStressZonal'] = zonal + sign * epsilon * d_zonal
                ds['windStressMeridional'] = (
                    meridional + sign * epsilon * d_meridional
                )
            for name in ['windStressZonal', 'windStressMeridional']:
                ds[name].attrs = forcing[name].attrs
            self.write_model_dataset(ds, f'forcing_{case}.nc', config)

        ds_dirs = xr.Dataset()
        for direction, (d_zonal, d_meridional) in directions.items():
            ds_dirs[f'{direction}Zonal'] = d_zonal.assign_attrs(units='N m-2')
            ds_dirs[f'{direction}Meridional'] = d_meridional.assign_attrs(
                units='N m-2'
            )
        ds_dirs.attrs['epsilon'] = epsilon
        ds_dirs.attrs['description'] = (
            'Perturbation directions of the SOMA adjoint_fd forcing: the '
            'perturbed wind stress is the base wind stress plus or minus '
            'epsilon times a direction'
        )
        ds_dirs.to_netcdf('perturbation_directions.nc')


def _gaussian(lat, lon, lat0, lon0, length, radius):
    """
    A Gaussian of great-circle distance from (lat0, lon0) with e-folding
    radius ``length`` on a sphere of radius ``radius``
    """
    cos_dist = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(
        lat0
    ) * np.cos(lon - lon0)
    dist = radius * np.arccos(np.clip(cos_dist, -1.0, 1.0))
    return np.exp(-((dist / length) ** 2))

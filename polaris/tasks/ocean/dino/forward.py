import numpy as np

from polaris.constants import get_constant
from polaris.ocean.model import OceanModelStep, get_time_interval_string
from polaris.tasks.ocean.dino.init import dino_land_mask


class Forward(OceanModelStep):
    """
    A step for performing forward MPAS-Ocean runs as part of DINO-like
    tasks

    Attributes
    ----------
    resolution : float
        The nominal cell width (km)
    """

    def __init__(
        self,
        component,
        resolution,
        indir,
        graph_target,
        name='forward',
        ntasks=None,
        min_tasks=None,
        openmp_threads=1,
    ):
        """
        Create a new step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        resolution : float
            The nominal cell width (km)

        indir : str
            the directory the step is in, to which ``name`` will be appended

        graph_target : str
            The graph file used to partition the mesh

        name : str, optional
            the name of the step

        ntasks : int, optional
            the number of tasks the step would ideally use

        min_tasks : int, optional
            the number of tasks the step requires

        openmp_threads : int, optional
            the number of OpenMP threads the step will use
        """
        if min_tasks is None:
            min_tasks = ntasks
        super().__init__(
            component=component,
            name=name,
            indir=indir,
            ntasks=ntasks,
            min_tasks=min_tasks,
            update_eos=True,
            openmp_threads=openmp_threads,
            graph_target=graph_target,
        )
        self.resolution = resolution

        # make sure output is double precision
        self.add_yaml_file('polaris.ocean.config', 'output.yaml')

        self.add_horiz_mesh_input_file(target='../init/culled_mesh.nc')
        self.add_vert_coord_input_file(target='../init/vert_coord.nc')
        self.add_init_input_file(target='../init/init.nc')
        self.add_input_file(filename='forcing.nc', target='../init/forcing.nc')

        self.add_output_file(
            filename='output.nc',
            validate_vars=['temperature', 'salinity', 'normalVelocity'],
        )

    def dynamic_model_config(self, at_setup):
        super().dynamic_model_config(at_setup=at_setup)

        section = self.config['dino_forward']
        dx = 1e3 * self.resolution
        nu2 = section.getfloat('del2_velocity_scale') * dx
        nu4 = section.getfloat('viscosity_del4')
        kappa_gm = section.getfloat('gm_velocity_scale') * dx
        kappa_redi = section.getfloat('redi_velocity_scale') * dx

        replacements = dict(
            dt=get_time_interval_string(
                seconds=section.getfloat('dt_per_km') * self.resolution
            ),
            btr_dt=get_time_interval_string(
                seconds=section.getfloat('btr_dt_per_km') * self.resolution
            ),
            run_duration=get_time_interval_string(
                days=section.getfloat('run_duration')
            ),
            output_interval=get_time_interval_string(
                days=section.getfloat('output_interval')
            ),
            restart_interval=get_time_interval_string(
                days=section.getfloat('restart_interval')
            ),
            wall_slip_factor=section.getfloat('wall_slip_factor'),
            use_del2=nu2 > 0.0,
            nu2=nu2,
            use_del4=nu4 > 0.0,
            nu4=nu4,
            use_gm=kappa_gm > 0.0,
            kappa_gm=kappa_gm,
            use_redi=kappa_redi > 0.0,
            kappa_redi=kappa_redi,
            bottom_drag=section.getfloat('bottom_drag'),
        )
        self.add_yaml_file(
            'polaris.tasks.ocean.dino',
            'forward.yaml',
            template_replacements=replacements,
        )

    def compute_cell_count(self):
        """
        Compute the approximate number of ocean cells from the area of the
        land mask on a half-degree grid, used to constrain resources

        Returns
        -------
        cell_count : int
            The approximate number of cells in the mesh
        """
        radius = get_constant('mean_radius')
        lon, lat = np.meshgrid(
            np.arange(0.25, 360.0, 0.5), np.arange(-89.75, 90.0, 0.5)
        )
        land = dino_land_mask(self.config, lon, lat)
        weight = np.cos(np.deg2rad(lat))
        ocean_area = (
            4.0 * np.pi * radius**2 * np.sum(weight * ~land) / np.sum(weight)
        )
        cell_area = 0.5 * np.sqrt(3.0) * (1e3 * self.resolution) ** 2
        return int(ocean_area / cell_area)

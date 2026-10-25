from polaris.mesh.planar import compute_planar_hex_nx_ny
from polaris.ocean.model import OceanModelStep, get_time_interval_string
from polaris.tasks.ocean.reentrant_channel.init import get_domain_size


class Forward(OceanModelStep):
    """
    A step for performing forward MPAS-Ocean runs as part of reentrant
    channel tasks
    """

    def __init__(
        self,
        component,
        indir,
        graph_target='culled_graph.info',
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

        indir : str
            the directory the step is in, to which ``name`` will be appended

        graph_target : str, optional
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

        # make sure output is double precision
        self.add_yaml_file('polaris.ocean.config', 'output.yaml')

        self.add_horiz_mesh_input_file(target='../init/culled_mesh.nc')
        self.add_vert_coord_input_file(target='../init/vert_coord.nc')
        self.add_init_input_file(target='../init/init.nc')
        self.add_input_file(filename='forcing.nc', target='../init/forcing.nc')

        self.add_output_file(
            filename='output.nc',
            validate_vars=['layerThickness', 'normalVelocity'],
        )

    def dynamic_model_config(self, at_setup):
        super().dynamic_model_config(at_setup=at_setup)

        config = self.config
        section = config['reentrant_channel']
        resolution = section.getfloat('resolution')
        nu2 = section.getfloat('viscosity_del2')
        nu4 = section.getfloat('viscosity_del4')

        dt = get_time_interval_string(
            seconds=section.getfloat('dt_per_km') * resolution
        )
        btr_dt = get_time_interval_string(
            seconds=section.getfloat('btr_dt_per_km') * resolution
        )
        run_duration = get_time_interval_string(
            days=section.getfloat('run_duration')
        )
        output_interval = get_time_interval_string(
            days=section.getfloat('output_interval')
        )

        replacements = dict(
            dt=dt,
            btr_dt=btr_dt,
            run_duration=run_duration,
            output_interval=output_interval,
            wall_slip_factor=section.getfloat('wall_slip_factor'),
            use_del2=nu2 > 0.0,
            nu2=nu2,
            use_del4=nu4 > 0.0,
            nu4=nu4,
            bottom_drag=section.getfloat('bottom_drag'),
        )
        self.add_yaml_file(
            'polaris.tasks.ocean.reentrant_channel',
            'forward.yaml',
            template_replacements=replacements,
        )
        vert_levels = config.getint('vertical_grid', 'vert_levels')
        if vert_levels == 1:
            self.add_yaml_file('polaris.ocean.config', 'single_layer.yaml')

    def compute_cell_count(self):
        """
        Compute the approximate number of cells in the mesh, used to constrain
        resources

        Returns
        -------
        cell_count : int or None
            The approximate number of cells in the mesh
        """
        resolution = self.config.getfloat('reentrant_channel', 'resolution')
        lx, ly = get_domain_size(self.config)
        nx, ny = compute_planar_hex_nx_ny(lx, ly, resolution)
        return nx * ny

import math

import numpy as np

from polaris.ocean.model import OceanModelStep, get_time_interval_string

# Per-resolution settings from compass's SOMA forward step: time step and
# barotropic time step (s), biharmonic viscosity (m4 s-1) and the duration
# of the short (regression) runs (s), which is 5 time steps
RES_PARAMS = {
    32: dict(dt=1440.0, btr_dt=48.0, mom_del4=2.0e11, short_duration=7200.0),
    16: dict(dt=720.0, btr_dt=24.0, mom_del4=2.0e10, short_duration=3600.0),
    8: dict(dt=360.0, btr_dt=12.0, mom_del4=2.0e9, short_duration=1800.0),
    4: dict(dt=180.0, btr_dt=6.0, mom_del4=4.0e8, short_duration=900.0),
}


class Forward(OceanModelStep):
    """
    A step for performing a forward Omega run for SOMA tasks

    Attributes
    ----------
    resolution : int
        The resolution of the mesh in km

    long : bool
        Whether this is a 3-year run (otherwise 5 time steps)

    surface_restoring : bool
        Whether surface temperature restoring is on
    """

    def __init__(
        self, component, init, resolution, indir, long, surface_restoring
    ):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step

        resolution : int
            The resolution of the mesh in km

        indir : str
            The directory the step is in, to which ``name`` will be appended

        long : bool
            Whether this is a 3-year run (otherwise 5 time steps)

        surface_restoring : bool
            Whether surface temperature restoring is on
        """
        super().__init__(
            component=component,
            name='forward',
            indir=indir,
            openmp_threads=1,
            graph_target=f'{init.path}/graph.info',
            update_eos=True,
        )
        self.init_step = init
        self.resolution = resolution
        self.long = long
        self.surface_restoring = surface_restoring
        self.add_output_file(
            'output.nc', validate_vars=['temperature', 'layerThickness']
        )

    def setup(self):
        init = self.init_step
        self.add_horiz_mesh_input_file(
            work_dir_target=f'{init.path}/{self.get_horiz_mesh_filename()}'
        )
        self.add_vert_coord_input_file(
            work_dir_target=f'{init.path}/{self.get_vert_coord_filename()}'
        )
        self.add_init_input_file(
            work_dir_target=f'{init.path}/{self.get_init_filename()}'
        )
        self.add_input_file(
            filename=self.get_forcing_filename(),
            work_dir_target=f'{init.path}/{self.get_forcing_filename()}',
        )
        super().setup()

    def compute_cell_count(self):
        """
        Estimate the number of cells in the culled basin from its area
        """
        section = self.config['soma']
        width = section.getfloat('domain_width')
        shelf_width = section.getfloat('shelf_width')
        coast_radius = width * math.sqrt(1.0 - shelf_width)
        cell_area = 0.5 * math.sqrt(3.0) * (1.0e3 * self.resolution) ** 2
        return max(1, math.ceil(math.pi * coast_radius**2 / cell_area))

    def dynamic_model_config(self, at_setup):
        super().dynamic_model_config(at_setup)
        config = self.config
        section = config['soma']
        params = RES_PARAMS[self.resolution]
        dt = params['dt']

        if self.long:
            long_section = config['soma_long']
            duration = 86400.0 * long_section.getfloat('run_duration')
            output_interval = 86400.0 * long_section.getfloat(
                'output_interval'
            )
            restart_interval = 86400.0 * long_section.getfloat(
                'restart_interval'
            )
        else:
            duration = params['short_duration']
            # one history record and one restart at the end of the run
            output_interval = duration
            restart_interval = duration

        for name, interval in [
            ('run duration', duration),
            ('output interval', output_interval),
            ('restart interval', restart_interval),
        ]:
            if not np.isclose(interval / dt, round(interval / dt)):
                raise ValueError(f'The {name} must be a multiple of dt')
            if not interval.is_integer() or interval > np.iinfo(np.int32).max:
                raise ValueError(
                    f'The {name} must be whole seconds within the signed '
                    '32-bit stream-frequency range'
                )

        replacements = {
            'dt': get_time_interval_string(seconds=dt),
            'btr_dt': get_time_interval_string(seconds=params['btr_dt']),
            'duration': get_time_interval_string(seconds=duration),
            'duration_seconds': str(int(duration)),
            'output_seconds': str(int(output_interval)),
            'restart_seconds': str(int(restart_interval)),
            'mom_del4': f'{params["mom_del4"]:g}',
            'forcing_filename': self.get_forcing_filename(),
        }
        for option in [
            'mom_del4_div_factor',
            'bottom_drag_coefficient',
            'background_diffusivity',
            'background_viscosity',
        ]:
            replacements[option] = f'{section.getfloat(option):g}'

        self.add_yaml_file(
            'polaris.tasks.ocean.soma',
            'forward.yaml',
            template_replacements=replacements,
        )
        if self.surface_restoring:
            self.add_yaml_file(
                'polaris.tasks.ocean.soma',
                'surface_restoring.yaml',
                template_replacements={
                    'piston_velocity': (
                        f'{section.getfloat("restoring_piston_velocity"):g}'
                    ),
                },
            )

    def run(self):
        """
        Check the staged wind forcing, then run the model
        """
        # Omega falls back to zero forcing after a read failure, so check the
        # staged file rather than silently running without wind.
        with self.open_model_dataset(self.get_forcing_filename()) as forcing:
            stress = forcing.windStressZonal.values
            if not np.all(np.isfinite(stress)):
                raise ValueError('Nonfinite wind stress in the forcing file')
            amplitude = self.config.getfloat('soma', 'wind_stress_amplitude')
            if amplitude != 0.0 and not np.any(np.abs(stress) > 0.0):
                raise ValueError('The staged wind stress is unexpectedly zero')
        super().run()

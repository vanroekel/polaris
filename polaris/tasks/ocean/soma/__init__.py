import os

from polaris import Task
from polaris.config import PolarisConfigParser
from polaris.tasks.ocean.soma.fd_analysis import FdAnalysis
from polaris.tasks.ocean.soma.forward import Forward
from polaris.tasks.ocean.soma.init import Init
from polaris.tasks.ocean.soma.perturb_forcing import CASES, PerturbForcing
from polaris.tasks.ocean.soma.viz import Viz

RESOLUTIONS = [32, 16, 8, 4]


def add_soma_tasks(component):
    """
    Add the Simulating Ocean Mesoscale Activity (SOMA) tasks, ported from
    compass's ocean/soma test group, to the ocean component

    component : polaris.tasks.ocean.Ocean
        the ocean component that the tasks will be added to
    """
    for resolution in RESOLUTIONS:
        resdir = f'spherical/soma/{resolution}km'
        config_filename = 'soma.cfg'
        config = PolarisConfigParser(
            filepath=os.path.join(component.name, resdir, config_filename)
        )
        config.add_from_package('polaris.ocean.eos', 'teos10.cfg')
        config.add_from_package('polaris.tasks.ocean.soma', config_filename)
        init = Init(component=component, resolution=resolution, indir=resdir)
        init.set_shared_config(config, link=config_filename)

        for name, long, surface_restoring in [
            ('default', False, False),
            ('long', True, False),
            ('surface_restoring', False, True),
        ]:
            task = Soma(
                component=component,
                resolution=resolution,
                indir=resdir,
                init=init,
                name=name,
                long=long,
                surface_restoring=surface_restoring,
            )
            task.set_shared_config(config, link=config_filename)
            component.add_task(task)

        comparison_tasks: list[Task] = [
            JaxCompare(
                component=component,
                resolution=resolution,
                indir=resdir,
                init=init,
            ),
            AdjointFd(
                component=component,
                resolution=resolution,
                indir=resdir,
                init=init,
            ),
        ]
        for comparison_task in comparison_tasks:
            comparison_task.set_shared_config(config, link=config_filename)
            component.add_task(comparison_task)


class Soma(Task):
    """
    A SOMA task: the shared init step, a forward run and, for the long
    tasks, a visualization step

    The ``default`` and ``surface_restoring`` tasks run 5 time steps for
    regression testing; ``long`` runs 3 years toward quasi-equilibrium.
    """

    def __init__(
        self,
        component,
        resolution,
        indir,
        init,
        name,
        long,
        surface_restoring,
    ):
        """
        Create the task

        Parameters
        ----------
        component : polaris.tasks.ocean.Ocean
            The ocean component that this task belongs to

        resolution : int
            The resolution of the mesh in km

        indir : str
            The directory the task is in, to which ``name`` will be appended

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step

        name : str
            The name of the task

        long : bool
            Whether to run 3 years (otherwise 5 time steps)

        surface_restoring : bool
            Whether to restore surface temperature
        """
        super().__init__(component=component, name=name, indir=indir)
        self.add_step(init, symlink='init')
        forward = Forward(
            component=component,
            init=init,
            resolution=resolution,
            indir=self.subdir,
            long=long,
            surface_restoring=surface_restoring,
        )
        self.add_step(forward)
        if long:
            self.add_step(
                Viz(
                    component=component,
                    init=init,
                    forward=forward,
                    indir=self.subdir,
                )
            )


class JaxCompare(Task):
    """
    A SOMA task for comparing Omega with its JAX port step by step: a short
    forward run with history every time step, in the configuration of the
    ``soma_jax_compare`` config section (by default KPP off and the
    Centered pressure gradient, which is all the JAX port supports)
    """

    def __init__(self, component, resolution, indir, init):
        """
        Create the task

        Parameters
        ----------
        component : polaris.tasks.ocean.Ocean
            The ocean component that this task belongs to

        resolution : int
            The resolution of the mesh in km

        indir : str
            The directory the task is in, to which ``name`` will be appended

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step
        """
        super().__init__(component=component, name='jax_compare', indir=indir)
        self.add_step(init, symlink='init')
        self.add_step(
            Forward(
                component=component,
                init=init,
                resolution=resolution,
                indir=self.subdir,
                long=False,
                surface_restoring=False,
                comparison='soma_jax_compare',
            )
        )


class AdjointFd(Task):
    """
    A SOMA task with the Omega half of an adjoint gradient check: forward
    runs with the wind stress perturbed by +/- epsilon along two
    directions, and the central finite-difference derivatives of two cost
    functions of the final state along each (see
    ``polaris.tasks.ocean.soma.fd_analysis``)
    """

    def __init__(self, component, resolution, indir, init):
        """
        Create the task

        Parameters
        ----------
        component : polaris.tasks.ocean.Ocean
            The ocean component that this task belongs to

        resolution : int
            The resolution of the mesh in km

        indir : str
            The directory the task is in, to which ``name`` will be appended

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step
        """
        super().__init__(component=component, name='adjoint_fd', indir=indir)
        self.add_step(init, symlink='init')
        perturb = PerturbForcing(
            component=component, init=init, indir=self.subdir
        )
        self.add_step(perturb)
        forward_steps = {}
        for case in CASES:
            forward = Forward(
                component=component,
                init=init,
                resolution=resolution,
                indir=self.subdir,
                long=False,
                surface_restoring=False,
                name=f'forward_{case}',
                comparison='soma_adjoint_fd',
                forcing_step=perturb,
                forcing_source=f'forcing_{case}.nc',
            )
            self.add_step(forward)
            forward_steps[case] = forward
        self.add_step(
            FdAnalysis(
                component=component,
                init=init,
                forward_steps=forward_steps,
                indir=self.subdir,
            )
        )

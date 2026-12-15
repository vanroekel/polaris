import os

from polaris import Task
from polaris.config import PolarisConfigParser
from polaris.tasks.ocean.soma.forward import Forward
from polaris.tasks.ocean.soma.init import Init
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

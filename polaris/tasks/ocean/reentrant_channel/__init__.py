import os

from polaris import Task as Task
from polaris.config import PolarisConfigParser as PolarisConfigParser
from polaris.constants import get_constant
from polaris.tasks.ocean.reentrant_channel.forward import Forward as Forward
from polaris.tasks.ocean.reentrant_channel.init import Init as Init
from polaris.tasks.ocean.reentrant_channel.viz import Viz as Viz

# the tasks, in the order of the test ladder, each with a config file of the
# same name that overrides reentrant_channel.cfg
TASK_NAMES = ['seam', 'tip', 'wind_flat', 'wind_sill']


def add_reentrant_channel_tasks(component):
    """
    Add tasks for planar reentrant channel tests to the ocean component

    component : polaris.tasks.ocean.Ocean
        the ocean component that the tasks will be added to
    """
    group_name = 'reentrant_channel'
    for task_name in TASK_NAMES:
        filepath = os.path.join(
            component.name, 'planar', group_name, task_name, f'{task_name}.cfg'
        )
        config = PolarisConfigParser(filepath=filepath)
        config.add_from_package('polaris.ocean.eos', 'constant.cfg')
        config.add_from_package(
            f'polaris.tasks.ocean.{group_name}', f'{group_name}.cfg'
        )
        config.add_from_package(
            f'polaris.tasks.ocean.{group_name}', f'{task_name}.cfg'
        )
        # Set rhoref to the PCD value only at setup so that if the
        # user wants to run with a different value by changing the cfg
        # before runtime, they can
        config.set(
            'ocean',
            'eos_constant_rhoref',
            value=f'{get_constant("seawater_density_reference"):02g}',
        )
        task = ReentrantChannel(component=component, name=task_name)
        task.set_shared_config(config, link=f'{task_name}.cfg')
        component.add_task(task)


class ReentrantChannel(Task):
    """
    A reentrant channel task creates a periodic planar mesh (optionally with
    a continent that is open only across the channel band) and an initial
    condition, performs a forward run and analyzes the results.  The tasks
    differ only in their config options.
    """

    def __init__(self, component, name, indir=None):
        """
        Create the task

        Parameters
        ----------
        component : polaris.tasks.ocean.Ocean
            The ocean component that this task belongs to

        name : str
            The name of the task, which is also the name of its config file

        indir : str, optional
            The directory the task is in, to which ``name`` will be appended
        """
        if indir is None:
            indir = 'planar/reentrant_channel'
        super().__init__(component=component, name=name, indir=indir)

        init_step = Init(component=component, indir=self.subdir)
        self.add_step(init_step)

        self.add_step(
            Forward(
                component=component,
                indir=self.subdir,
                graph_target=f'{init_step.path}/culled_graph.info',
            )
        )

        self.add_step(Viz(component=component, indir=self.subdir))

import os

from polaris import Task as Task
from polaris.config import PolarisConfigParser as PolarisConfigParser
from polaris.mesh.base import add_spherical_base_mesh_step
from polaris.tasks.ocean.dino.forward import Forward as Forward
from polaris.tasks.ocean.dino.init import Init as Init
from polaris.tasks.ocean.dino.viz import Viz as Viz

# the zonal layouts: one basin with a 360-degree channel, or identical
# sectors repeated around the globe
LAYOUTS = ['all_land', 'sectors']

# nominal cell widths (km) of the quasi-uniform base meshes; 120 km is
# close to DINO's R1 at mid-latitudes
RESOLUTIONS = [120.0]


def add_dino_tasks(component):
    """
    Add DINO-like tasks on the full sphere to the ocean component

    component : polaris.tasks.ocean.Ocean
        the ocean component that the tasks will be added to
    """
    for resolution in RESOLUTIONS:
        base_mesh, res_str = add_spherical_base_mesh_step(
            prefix='qu', min_res=resolution
        )
        for layout in LAYOUTS:
            indir = f'spherical/dino/{layout}'
            filepath = os.path.join(component.name, indir, res_str, 'dino.cfg')
            config = PolarisConfigParser(filepath=filepath)
            # TEOS-10 for Omega becomes Jackett-McDougall for MPAS-Ocean
            config.add_from_package('polaris.ocean.eos', 'teos10.cfg')
            config.add_from_package('polaris.tasks.ocean.dino', 'dino.cfg')
            config.set('dino', 'layout', layout)
            task = Dino(
                component=component,
                base_mesh=base_mesh,
                resolution=resolution,
                res_str=res_str,
                indir=indir,
            )
            task.set_shared_config(config, link='dino.cfg')
            component.add_task(task)


class Dino(Task):
    """
    A DINO-like task culls a global quasi-uniform mesh to one of the
    layouts, creates the initial condition and annual-mean forcing,
    performs a forward run and analyzes the results
    """

    def __init__(self, component, base_mesh, resolution, res_str, indir):
        """
        Create the task

        Parameters
        ----------
        component : polaris.tasks.ocean.Ocean
            The ocean component that this task belongs to

        base_mesh : polaris.Step
            The shared step that creates the global base mesh

        resolution : float
            The nominal cell width (km)

        res_str : str
            The resolution as a string (e.g. ``120km``), the task's name

        indir : str
            The directory the task is in, to which ``res_str`` will be
            appended
        """
        super().__init__(component=component, name=res_str, indir=indir)

        self.add_step(base_mesh, symlink='base_mesh')
        init_step = Init(
            component=component, base_mesh=base_mesh, indir=self.subdir
        )
        self.add_step(init_step)
        self.add_step(
            Forward(
                component=component,
                resolution=resolution,
                indir=self.subdir,
                graph_target=f'{init_step.path}/culled_graph.info',
            )
        )
        self.add_step(Viz(component=component, indir=self.subdir))

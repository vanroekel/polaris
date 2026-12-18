import json

import numpy as np

from polaris.ocean.model import OceanIOStep
from polaris.ocean.model.layer_mass import MASS_THICKNESS_VARIABLES
from polaris.tasks.ocean.soma.perturb_forcing import CASES

COST_FUNCTIONS = ['kinetic_energy', 'shelf_sst']


class FdAnalysis(OceanIOStep):
    """
    A step for computing the cost functions of the adjoint_fd forward runs
    and their central finite-difference directional derivatives

    The cost functions of the final state are

    ``kinetic_energy``
        the volume integral of 0.5 u^2 over the edges, sum over edges e
        with two cells and layers k of 0.5 u_ek^2 h_ek dc_e dv_e / 2, with
        h_ek the mean of the layer thickness in the two cells (m5 s-2)

    ``shelf_sst``
        the area-weighted mean temperature of the top layer of the cells
        shallower than ``shelf_depth`` (degC)

    The results go to ``fd_derivatives.json``: the cost functions of each
    run and, for each direction, (J(+eps) - J(-eps)) / (2 eps) and
    (J(+eps) + J(-eps) - 2 J(0)) / |J(+eps) - J(-eps)|, a measure of the
    nonlinearity at this epsilon.
    """

    def __init__(self, component, init, forward_steps, indir):
        """
        Create the step

        Parameters
        ----------
        component : polaris.Component
            The component the step belongs to

        init : polaris.tasks.ocean.soma.init.Init
            The shared init step

        forward_steps : dict
            The forward step of each case in
            ``polaris.tasks.ocean.soma.perturb_forcing.CASES``

        indir : str
            The directory the step is in, to which ``name`` will be appended
        """
        super().__init__(component=component, name='fd_analysis', indir=indir)
        self.init_step = init
        self.forward_steps = forward_steps
        self.add_output_file(filename='fd_derivatives.json')

    def setup(self):
        super().setup()
        init = self.init_step
        self.add_input_file(
            filename='mesh.nc',
            work_dir_target=f'{init.path}/{self.get_horiz_mesh_filename()}',
        )
        self.add_input_file(
            filename='vert_coord.nc',
            work_dir_target=f'{init.path}/{self.get_vert_coord_filename()}',
        )
        for case, step in self.forward_steps.items():
            self.add_input_file(
                filename=f'output_{case}.nc',
                work_dir_target=f'{step.path}/output.nc',
            )

    def run(self):
        """
        Compute the cost functions and the finite-difference derivatives
        """
        section = self.config['soma_adjoint_fd']
        epsilon = section.getfloat('epsilon')
        with self.open_model_dataset('mesh.nc') as ds_mesh:
            mesh = ds_mesh.load()
        with self.open_model_dataset('vert_coord.nc') as ds_vert:
            bottom_depth = ds_vert.bottomDepth.values
        geometry = _geometry(mesh, bottom_depth, section)
        thickness_name = MASS_THICKNESS_VARIABLES[
            self.config.get('ocean', 'model')
        ]

        costs = {}
        for case in CASES:
            ds = self.open_model_dataset(
                f'output_{case}.nc', decode_times=False
            )
            time_name = 'time' if 'time' in ds.dims else 'Time'
            final = ds.isel({time_name: -1})
            costs[case] = _costs(
                geometry,
                final.normalVelocity.values,
                final[thickness_name].values,
                final.temperature.values,
            )
            ds.close()

        results = {
            'epsilon': epsilon,
            'cost_functions': costs,
            'directions': {},
        }
        base = np.array([costs['base'][name] for name in COST_FUNCTIONS])
        for direction in ['scale', 'bump']:
            plus = np.array(
                [costs[f'{direction}_plus'][name] for name in COST_FUNCTIONS]
            )
            minus = np.array(
                [costs[f'{direction}_minus'][name] for name in COST_FUNCTIONS]
            )
            derivative = (plus - minus) / (2.0 * epsilon)
            asymmetry = (plus + minus - 2.0 * base) / np.abs(plus - minus)
            results['directions'][direction] = {
                name: {
                    'central_difference': float(derivative[index]),
                    'asymmetry': float(asymmetry[index]),
                }
                for index, name in enumerate(COST_FUNCTIONS)
            }
            for index, name in enumerate(COST_FUNCTIONS):
                self.logger.info(
                    f'{direction:6s} {name:15s} dJ/d(eps) = '
                    f'{derivative[index]:.9e}  asymmetry '
                    f'{asymmetry[index]:.2e}'
                )
        with open('fd_derivatives.json', 'w') as f:
            json.dump(results, f, indent=2)


def _geometry(mesh, bottom_depth, section):
    """
    Edge and cell weights of the cost functions
    """
    cells_on_edge = mesh.cellsOnEdge.values - 1
    interior = np.all(cells_on_edge >= 0, axis=1)
    edge_area = 0.5 * mesh.dcEdge.values * mesh.dvEdge.values
    shelf = bottom_depth < section.getfloat('shelf_depth')
    cell_weight = np.where(shelf, mesh.areaCell.values, 0.0)
    return dict(
        cells_on_edge=np.where(interior[:, np.newaxis], cells_on_edge, 0),
        edge_weight=np.where(interior, edge_area, 0.0),
        cell_weight=cell_weight / cell_weight.sum(),
    )


def _costs(geometry, velocity, thickness, temperature):
    """
    The cost functions of one state; inactive layers (NaN in Omega
    output) contribute nothing
    """
    velocity = np.nan_to_num(velocity)
    thickness = np.nan_to_num(thickness)
    cells_on_edge = geometry['cells_on_edge']
    edge_thickness = 0.5 * (
        thickness[cells_on_edge[:, 0]] + thickness[cells_on_edge[:, 1]]
    )
    kinetic_energy = np.sum(
        0.5
        * velocity**2
        * edge_thickness
        * geometry['edge_weight'][:, np.newaxis]
    )
    shelf_sst = np.sum(geometry['cell_weight'] * temperature[:, 0])
    return {
        'kinetic_energy': float(kinetic_energy),
        'shelf_sst': float(shelf_sst),
    }

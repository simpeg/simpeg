import weakref

import discretize
import numpy as np
import pytest

from simpeg import maps
from simpeg.electromagnetics import time_domain as tdem
from simpeg.utils.solver_utils import get_default_solver


@pytest.mark.parametrize(
    "simulation_class",
    [tdem.Simulation3DMagneticFluxDensity, tdem.Simulation3DElectricField],
)
def test_one_factor_at_a_time(simulation_class):
    """With `store_factors=False`, no old factor is alive when a new one is built."""
    live = weakref.WeakSet()

    class TrackedSolver(get_default_solver()):
        def __init__(self, A, **kwargs):
            assert len(live) == 0, "a previous factor is still alive"
            super().__init__(A, **kwargs)
            live.add(self)

    mesh = discretize.TensorMesh([8, 8, 8], origin="CCC")
    rx = tdem.receivers.PointMagneticFluxTimeDerivative(
        np.array([[0.0, 0.0, 0.0]]), np.array([1.5e-5, 4e-5, 1e-4]), "z"
    )
    src = tdem.sources.MagDipole([rx], location=np.array([0.0, 0.0, 1.0]))
    sim = simulation_class(
        mesh,
        survey=tdem.Survey([src]),
        time_steps=[(1e-5, 2), (2e-5, 2), (5e-5, 2)],
        sigmaMap=maps.ExpMap(mesh),
        solver=TrackedSolver,
        store_factors=False,
    )

    m = np.full(mesh.n_cells, np.log(1e-2))
    f = sim.fields(m)
    sim.Jvec(m, m, f=f)
    sim.Jtvec(m, np.ones(sim.survey.nD), f=f)

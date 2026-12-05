"""Receiver locations in one-dimensional finite-volume NSEM."""

import numpy as np
import pytest
from discretize import TensorMesh
from scipy.constants import mu_0

from simpeg import maps
from simpeg.electromagnetics import natural_source as nsem


@pytest.mark.parametrize(
    "simulation_class", [nsem.Simulation1DElectricField, nsem.Simulation1DMagneticField]
)
def test_1d_impedance_uses_separate_magnetic_locations(simulation_class):
    mesh = TensorMesh([[(75.0, 24, -1.32), (75.0, 32), (75.0, 24, 1.28)]], "N")
    mesh.origin = [-mesh.h[0][:-24].sum()]
    model = np.log(np.where(mesh.cell_centers < 0.0, 0.1, 1e-8))
    z_air = mesh.cell_centers[mesh.cell_centers > 0.0][0]
    locations_e = np.array([[0.0], [0.0]])
    locations_h = np.array([[-z_air], [z_air]])
    receiver = nsem.receivers.Impedance(
        locations_e,
        locations_h=locations_h,
        orientation="xy",
        component="apparent_resistivity",
    )
    source = nsem.sources.Planewave([receiver], frequency=10.0)
    sim = simulation_class(
        mesh, survey=nsem.Survey([source]), sigmaMap=maps.ExpMap(mesh)
    )

    fields = sim.fields(model)
    e_grid = fields.aliasFields["e"][1]
    h_grid = fields.aliasFields["h"][1]
    e = mesh.get_interpolation_matrix(locations_e, e_grid) @ fields[source, "e"][:, 0]
    h = mesh.get_interpolation_matrix(locations_h, h_grid) @ fields[source, "h"][:, 0]
    expected = np.abs(e / h) ** 2 / (2.0 * np.pi * mu_0 * source.frequency)
    np.testing.assert_allclose(sim.dpred(model, f=fields), expected, rtol=1e-8)

    step = 1e-4
    dm = np.cos(np.arange(mesh.nC)) * (mesh.cell_centers < 0.0)
    finite_difference = (
        sim.dpred(model + step * dm) - sim.dpred(model - step * dm)
    ) / (2 * step)
    jv = sim.Jvec(model, dm, f=fields)
    np.testing.assert_allclose(jv, finite_difference, rtol=1e-3, atol=2e-4)

    residual = np.array([0.25, -0.7])
    np.testing.assert_allclose(
        dm @ sim.Jtvec(model, residual, f=fields), residual @ jv, rtol=1e-8
    )

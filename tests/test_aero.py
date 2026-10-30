"""Testes da fisica basica de aerodinamica e propulsao.

Verifica sustentacao, arrasto e fator de carga em pontos conhecidos, e
confirma as derivadas analiticas dos componentes por complex step.
"""
import numpy as np
import openmdao.api as om
import pytest

from src.physics.aero import AeroComp
from src.physics.propulsion import PropulsionComp


def _build_aero_problem(num_nodes=3, **overrides):
    options = dict(
        num_nodes=num_nodes,
        wing_area=1.0,
        cd0=0.02,
        induced_drag_factor_k=0.04,
        air_density=1.225,
        mass=6.9,
    )
    options.update(overrides)
    prob = om.Problem()
    prob.model.add_subsystem("aero", AeroComp(**options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_lift_drag_known_point():
    prob = _build_aero_problem(num_nodes=1)
    prob.set_val("v", 10.0, units="m/s")
    prob.set_val("CL", 0.5, units=None)
    prob.run_model()

    rho, S, cd0, k = 1.225, 1.0, 0.02, 0.04
    v, CL = 10.0, 0.5
    L_expected = 0.5 * rho * v**2 * S * CL
    CD_expected = cd0 + k * CL**2
    D_expected = 0.5 * rho * v**2 * S * CD_expected

    assert prob.get_val("L", units="N")[0] == pytest.approx(L_expected)
    assert prob.get_val("D", units="N")[0] == pytest.approx(D_expected)
    assert prob.get_val("CD")[0] == pytest.approx(CD_expected)


def test_load_factor_level_flight():
    # Em voo nivelado equilibrado, a sustentacao iguala o peso, n = 1.
    mass = 6.9
    g = 9.80665
    rho, S = 1.225, 1.0
    v = 10.0
    cl_level = (2.0 * mass * g) / (rho * v**2 * S)

    prob = _build_aero_problem(num_nodes=1, mass=mass)
    prob.set_val("v", v, units="m/s")
    prob.set_val("CL", cl_level, units=None)
    prob.run_model()

    assert prob.get_val("load_factor")[0] == pytest.approx(1.0, rel=1e-6)


def test_load_factor_scales_with_lift():
    prob = _build_aero_problem(num_nodes=2, mass=6.9)
    prob.set_val("v", [10.0, 10.0], units="m/s")
    prob.set_val("CL", [0.3, 0.6], units=None)
    prob.run_model()

    n = prob.get_val("load_factor")
    # CL duplica, a sustentacao duplica, logo o fator de carga tambem duplica, a v constante.
    assert n[1] == pytest.approx(2.0 * n[0], rel=1e-6)


def test_aero_partials_match_complex_step():
    prob = _build_aero_problem(num_nodes=4)
    rng = np.random.default_rng(0)
    prob.set_val("v", rng.uniform(6.0, 15.0, size=4), units="m/s")
    prob.set_val("CL", rng.uniform(0.1, 1.0, size=4), units=None)
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            # Pares nao declarados, como CD em relacao a v, nao tem J_fwd
            # porque a derivada e nula, sem termo cruzado.
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


def _build_propulsion_problem(num_nodes=3, **overrides):
    options = dict(num_nodes=num_nodes, propulsive_efficiency=0.6)
    options.update(overrides)
    prob = om.Problem()
    prob.model.add_subsystem("propulsion", PropulsionComp(**options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_thrust_known_point():
    prob = _build_propulsion_problem(num_nodes=1, propulsive_efficiency=0.6)
    prob.set_val("P", 45.0, units="W")
    prob.set_val("v", 9.0, units="m/s")
    prob.run_model()

    T_expected = 0.6 * 45.0 / 9.0
    assert prob.get_val("T", units="N")[0] == pytest.approx(T_expected)


def test_propulsion_partials_match_complex_step():
    prob = _build_propulsion_problem(num_nodes=4)
    rng = np.random.default_rng(1)
    prob.set_val("P", rng.uniform(10.0, 100.0, size=4), units="W")
    prob.set_val("v", rng.uniform(6.0, 15.0, size=4), units="m/s")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)

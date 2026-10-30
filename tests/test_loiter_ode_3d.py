"""Testes do ODE de loiter tridimensional, Fase tres.

Verifica primeiro BankedFlightCLComp isoladamente, a generalizacao do CL
de equilibrio de voo nivelado para uma volta coordenada, com derivadas
por complex step, e a reducao ao caso de voo nivelado da Fase dois a phi
igual a zero. Depois Kinematics3DComp isoladamente, tambem com derivadas
por complex step. Depois ZoneDistanceComp isoladamente, a distancia ao
quadrado ao centro da zona de vigilancia usada pela restricao de trajeto
de zona da orbita de forma livre, ver a nota de cabecalho de
src/phases/phase3_loiter_3d.py, tambem com derivadas por complex step.
Por fim o grupo Loiter3DODE completo, confirmando que o fator de carga
bate certo com 1 / cos(phi) e que a potencia solar responde ao
pranchamento atraves da normal do painel.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import pytest

from src.ode.loiter_ode import LevelFlightCLComp
from src.ode.loiter_ode_3d import BankedFlightCLComp, Kinematics3DComp, Loiter3DODE, ZoneDistanceComp
from src.physics.aero import AeroComp


MASS = 6.9
WING_AREA = 1.5
AIR_DENSITY = 1.225
GRAVITY = 9.80665


def _build_banked_flight_problem(num_nodes=3):
    prob = om.Problem()
    prob.model.add_subsystem(
        "banked_flight",
        BankedFlightCLComp(num_nodes=num_nodes, mass=MASS, wing_area=WING_AREA, air_density=AIR_DENSITY, gravity=GRAVITY),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)
    return prob


def test_banked_flight_cl_reduces_to_level_flight_cl_at_zero_bank():
    v = np.array([6.5, 9.0, 15.0])

    prob_banked = _build_banked_flight_problem(num_nodes=3)
    prob_banked.set_val("v", v, units="m/s")
    prob_banked.set_val("phi", [0.0, 0.0, 0.0], units="rad")
    prob_banked.run_model()

    prob_level = om.Problem()
    prob_level.model.add_subsystem(
        "level_flight",
        LevelFlightCLComp(num_nodes=3, mass=MASS, wing_area=WING_AREA, air_density=AIR_DENSITY, gravity=GRAVITY),
        promotes=["*"],
    )
    prob_level.setup()
    prob_level.set_val("v", v, units="m/s")
    prob_level.run_model()

    np.testing.assert_allclose(prob_banked.get_val("CL"), prob_level.get_val("CL"), rtol=1e-12)


def test_banked_flight_gives_load_factor_equal_to_one_over_cosine_phi():
    """CL de BankedFlightCLComp, encadeado com AeroComp, da load_factor = 1 / cos(phi), o custo do pranchamento."""
    prob = om.Problem()
    prob.model.add_subsystem(
        "banked_flight",
        BankedFlightCLComp(num_nodes=3, mass=MASS, wing_area=WING_AREA, air_density=AIR_DENSITY, gravity=GRAVITY),
        promotes=["*"],
    )
    prob.model.add_subsystem(
        "aero",
        AeroComp(
            num_nodes=3,
            wing_area=WING_AREA,
            cd0=0.02,
            induced_drag_factor_k=0.025,
            air_density=AIR_DENSITY,
            mass=MASS,
            gravity=GRAVITY,
        ),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)

    phi = np.radians([0.0, 20.0, 40.0])
    prob.set_val("v", [9.0, 9.0, 9.0], units="m/s")
    prob.set_val("phi", phi, units="rad")
    prob.run_model()

    expected_load_factor = 1.0 / np.cos(phi)
    np.testing.assert_allclose(prob.get_val("load_factor"), expected_load_factor, rtol=1e-9)


def test_banked_flight_cl_partials_match_complex_step():
    prob = _build_banked_flight_problem(num_nodes=4)
    rng = np.random.default_rng(7)
    prob.set_val("v", rng.uniform(6.0, 16.0, size=4), units="m/s")
    prob.set_val("phi", rng.uniform(-0.6, 0.6, size=4), units="rad")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


def _build_kinematics_problem(num_nodes=4):
    prob = om.Problem()
    prob.model.add_subsystem("kinematics", Kinematics3DComp(num_nodes=num_nodes, gravity=GRAVITY), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_kinematics_matches_manual_formulas():
    prob = _build_kinematics_problem(num_nodes=3)
    v = np.array([9.0, 10.0, 8.0])
    psi = np.array([0.0, np.pi / 2.0, np.pi])
    phi = np.array([0.1, 0.2, -0.15])
    prob.set_val("v", v, units="m/s")
    prob.set_val("psi", psi, units="rad")
    prob.set_val("phi", phi, units="rad")
    prob.run_model()

    np.testing.assert_allclose(prob.get_val("x_dot", units="m/s"), v * np.cos(psi), atol=1e-9)
    np.testing.assert_allclose(prob.get_val("y_dot", units="m/s"), v * np.sin(psi), atol=1e-9)
    np.testing.assert_allclose(prob.get_val("psi_dot", units="rad/s"), GRAVITY * np.tan(phi) / v, atol=1e-9)


def test_kinematics_zero_bank_gives_straight_line():
    """A phi igual a zero psi_dot e nulo, voo retilineo, sem qualquer volta."""
    prob = _build_kinematics_problem(num_nodes=1)
    prob.set_val("v", [9.0], units="m/s")
    prob.set_val("psi", [0.3], units="rad")
    prob.set_val("phi", [0.0], units="rad")
    prob.run_model()

    assert prob.get_val("psi_dot", units="rad/s")[0] == pytest.approx(0.0, abs=1e-12)


def test_kinematics_partials_match_complex_step():
    prob = _build_kinematics_problem(num_nodes=4)
    rng = np.random.default_rng(8)
    prob.set_val("v", rng.uniform(6.0, 16.0, size=4), units="m/s")
    prob.set_val("psi", rng.uniform(0.0, 2.0 * np.pi, size=4), units="rad")
    prob.set_val("phi", rng.uniform(-0.6, 0.6, size=4), units="rad")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


def _build_zone_distance_problem(num_nodes=4):
    prob = om.Problem()
    prob.model.add_subsystem("zone_distance", ZoneDistanceComp(num_nodes=num_nodes), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_zone_distance_matches_manual_formula():
    """radius_sq e exatamente x ao quadrado mais y ao quadrado, a distancia ao centro da zona."""
    prob = _build_zone_distance_problem(num_nodes=4)
    x = np.array([0.0, 30.0, -50.0, 12.0])
    y = np.array([0.0, -40.0, 50.0, -5.0])
    prob.set_val("x", x, units="m")
    prob.set_val("y", y, units="m")
    prob.run_model()

    np.testing.assert_allclose(prob.get_val("radius_sq", units="m**2"), x**2 + y**2, atol=1e-9)


def test_zone_distance_partials_match_complex_step():
    prob = _build_zone_distance_problem(num_nodes=4)
    rng = np.random.default_rng(11)
    prob.set_val("x", rng.uniform(-100.0, 100.0, size=4), units="m")
    prob.set_val("y", rng.uniform(-100.0, 100.0, size=4), units="m")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


LOITER3D_BATTERY_CAPACITY_J = 2592000.0  # 720 W*h, aeronave sintetica de teste, convertidos para J


def _build_loiter3d_problem(num_nodes=2):
    prob = om.Problem()
    prob.model.add_subsystem(
        "loiter3d",
        Loiter3DODE(
            num_nodes=num_nodes,
            mass=MASS,
            wing_area=WING_AREA,
            cd0=0.02,
            induced_drag_factor_k=0.025,
            air_density=AIR_DENSITY,
            propulsive_efficiency=0.6,
            system_load_power=5.0,
            battery_capacity_energy=LOITER3D_BATTERY_CAPACITY_J,
            panel_area=1.4,
            harvest_efficiency=0.19,
            day_of_year=172,
            latitude=40.33,
            linke_turbidity=3.0,
            clearness_index=1.0,
        ),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)
    return prob


def test_loiter3d_load_factor_matches_banked_turn_formula():
    prob = _build_loiter3d_problem(num_nodes=2)
    phi = np.radians([15.0, 30.0])
    prob.set_val("t", [10.0, 10.0], units="h")
    prob.set_val("h", [1000.0, 1000.0], units="m")
    prob.set_val("v", [9.0, 9.0], units="m/s")
    prob.set_val("psi", [0.0, 1.0], units="rad")
    prob.set_val("phi", phi, units="rad")
    prob.set_val("E", [0.5 * LOITER3D_BATTERY_CAPACITY_J, 0.5 * LOITER3D_BATTERY_CAPACITY_J], units="J")
    prob.run_model()

    np.testing.assert_allclose(prob.get_val("load_factor"), 1.0 / np.cos(phi), rtol=1e-9)


def test_loiter3d_solar_power_varies_with_heading_at_fixed_bank():
    """Com phi fixo e nao nulo, a potencia solar varia com o rumo psi, o painel aponta para direcoes diferentes."""
    prob = _build_loiter3d_problem(num_nodes=4)
    prob.set_val("t", [9.0, 9.0, 9.0, 9.0], units="h")
    prob.set_val("h", [1000.0] * 4, units="m")
    prob.set_val("v", [9.0] * 4, units="m/s")
    prob.set_val("psi", np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False), units="rad")
    prob.set_val("phi", np.radians([30.0] * 4), units="rad")
    prob.set_val("E", [0.5 * LOITER3D_BATTERY_CAPACITY_J] * 4, units="J")
    prob.run_model()

    P_solar = prob.get_val("P_solar", units="W")
    assert np.ptp(P_solar) > 1e-6  # ha variacao apreciavel com o rumo


def test_loiter3d_zero_bank_matches_horizontal_panel_power():
    """A phi igual a zero, a potencia solar do Loiter3DODE reproduz o caso horizontal, painel vertical."""
    from src.physics import solar as solar_module

    prob = _build_loiter3d_problem(num_nodes=1)
    prob.set_val("t", [9.0], units="h")
    prob.set_val("h", [1000.0], units="m")
    prob.set_val("v", [9.0], units="m/s")
    prob.set_val("psi", [1.2], units="rad")
    prob.set_val("phi", [0.0], units="rad")
    prob.set_val("E", [0.5 * LOITER3D_BATTERY_CAPACITY_J], units="J")
    prob.run_model()

    G_expected = solar_module.clear_sky_global_horizontal(
        172, 9.0, np.radians(40.33), 1000.0, 3.0
    )
    P_expected = 0.19 * 1.4 * float(G_expected)
    assert prob.get_val("P_solar", units="W")[0] == pytest.approx(P_expected, rel=1e-9)


def test_loiter3d_partials_match_complex_step_or_finite_difference():
    prob = _build_loiter3d_problem(num_nodes=3)
    rng = np.random.default_rng(9)

    prob.set_val("t", rng.uniform(6.0, 18.0, size=3), units="h")
    prob.set_val("h", rng.uniform(500.0, 1500.0, size=3), units="m")
    prob.set_val("v", rng.uniform(7.0, 15.0, size=3), units="m/s")
    prob.set_val("psi", rng.uniform(0.0, 2.0 * np.pi, size=3), units="rad")
    prob.set_val("phi", rng.uniform(-0.5, 0.5, size=3), units="rad")
    prob.set_val("x", rng.uniform(-100.0, 100.0, size=3), units="m")
    prob.set_val("y", rng.uniform(-100.0, 100.0, size=3), units="m")
    prob.set_val(
        "E",
        [0.5 * LOITER3D_BATTERY_CAPACITY_J, 0.999 * LOITER3D_BATTERY_CAPACITY_J, 0.3 * LOITER3D_BATTERY_CAPACITY_J],
        units="J",
    )
    prob.run_model()

    # banked_flight, aero, panel_normal, energy_balance, kinematics e
    # zone_distance tem derivadas analiticas, verificadas por complex
    # step. O subsistema solar ja usa complex step internamente, ver a
    # nota em SolarPowerComp, por isso e verificado por diferencas
    # finitas, um metodo independente, tal como em
    # tests/test_loiter_ode.py.
    data = prob.check_partials(
        method="cs",
        out_stream=None,
        includes=["*.banked_flight", "*.aero", "*.panel_normal", "*.energy_balance", "*.kinematics", "*.zone_distance"],
    )
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-6, rtol=1e-4)

    data_solar = prob.check_partials(method="fd", out_stream=None, includes=["*.solar"])
    for comp_data in data_solar.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-4, rtol=1e-3)

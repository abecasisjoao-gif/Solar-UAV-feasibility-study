"""Testes do ODE de loiter e do balanco de energia da bateria.

Verifica primeiro LevelFlightCLComp isoladamente, o voo nivelado e exato
por construcao, sustentacao igual ao peso para qualquer velocidade, com
derivadas confirmadas por complex step. Depois o componente de balanco
de energia isoladamente, incluindo a saida P_net sem teto de capacidade,
com as suas derivadas analiticas tambem confirmadas por complex step, e
por fim o grupo LoiterODE completo, aerodinamica mais potencia solar mais
balanco de energia, num ponto de meio-dia, com energia a aumentar, e num
ponto de meia-noite, com energia so a diminuir.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import pytest

from src.ode.loiter_ode import LevelFlightCLComp, LoiterEnergyComp, LoiterODE


BATTERY_CAPACITY_J = 300000.0  # capacidade sintetica, em J, para os testes do balanco de energia


def _build_energy_problem(num_nodes=3, **overrides):
    options = dict(
        num_nodes=num_nodes,
        propulsive_efficiency=0.6,
        system_load_power=5.0,
        battery_capacity_energy=BATTERY_CAPACITY_J,
    )
    options.update(overrides)
    prob = om.Problem()
    prob.model.add_subsystem("energy", LoiterEnergyComp(**options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_energy_balance_known_point():
    prob = _build_energy_problem(num_nodes=1, propulsive_efficiency=0.6, system_load_power=5.0)
    prob.set_val("D", 3.0, units="N")
    prob.set_val("v", 9.0, units="m/s")
    prob.set_val("P_solar", 100.0, units="W")
    prob.set_val("E", 0.5 * BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    P_propulsion_expected = 3.0 * 9.0 / 0.6
    P_out_expected = P_propulsion_expected + 5.0
    assert prob.get_val("P_out", units="W")[0] == pytest.approx(P_out_expected)
    # Energia bem abaixo da capacidade, a(E) aproxima-se de um, sem limitacao pratica.
    assert prob.get_val("E_dot", units="W")[0] == pytest.approx(100.0 - P_out_expected, rel=1e-6)


def test_energy_balance_partials_match_complex_step():
    # Pontos escolhidos a dedo, nao aleatorios, para cobrir os quatro
    # regimes do fator de aceitacao de carga cruzados com os dois sinais
    # de P_net: longe da capacidade a descarregar, dentro da transicao a
    # carregar, dentro da transicao a descarregar, e acima da capacidade
    # a carregar, onde a(E) e a sua derivada sao ambos zero.
    prob = _build_energy_problem(num_nodes=4)
    prob.set_val("D", [5.0, 1.0, 8.0, 2.0], units="N")
    prob.set_val("v", [6.0, 6.0, 10.0, 6.0], units="m/s")
    prob.set_val("P_solar", [20.0, 100.0, 50.0, 150.0], units="W")
    prob.set_val("E", np.array([0.5, 0.995, 0.999, 1.05]) * BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


def test_energy_balance_charge_never_exceeds_capacity_at_full_charge():
    """Com a energia na capacidade e P_solar > P_out, E_dot deve ser <= 0.

    O fator de aceitacao de carga a(E) tende para zero a medida que E se
    aproxima da capacidade, por isso a bateria nunca ultrapassa a
    capacidade, mesmo com um excedente solar grande.
    """
    prob = _build_energy_problem(num_nodes=1, propulsive_efficiency=0.6, system_load_power=5.0)
    prob.set_val("D", 1.0, units="N")
    prob.set_val("v", 5.0, units="m/s")
    prob.set_val("P_solar", 500.0, units="W")  # excedente solar grande face ao consumo
    prob.set_val("E", BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    assert prob.get_val("E_dot", units="W")[0] <= 1e-6


def test_energy_balance_p_net_ignores_capacity_cap():
    """P_net e sempre P_solar menos P_out, mesmo quando E_dot fica travado perto da capacidade.

    Ao contrario de E_dot, P_net nao tem qualquer fator de aceitacao de
    carga, e a grandeza sem teto usada pelo segundo estado de energia da
    Fase dois, ver a nota de cabecalho do modulo e
    src/phases/phase2_loiter_solar.py.
    """
    prob = _build_energy_problem(num_nodes=1, propulsive_efficiency=0.6, system_load_power=5.0)
    prob.set_val("D", 1.0, units="N")
    prob.set_val("v", 5.0, units="m/s")
    prob.set_val("P_solar", 500.0, units="W")
    prob.set_val("E", BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    P_propulsion_expected = 1.0 * 5.0 / 0.6
    P_out_expected = P_propulsion_expected + 5.0
    assert prob.get_val("E_dot", units="W")[0] <= 1e-6
    assert prob.get_val("P_net", units="W")[0] == pytest.approx(500.0 - P_out_expected, rel=1e-6)


def test_energy_balance_charge_unrestricted_far_below_capacity():
    """Com a energia bem abaixo da capacidade, E_dot = P_solar - P_out, sem limitacao."""
    prob = _build_energy_problem(num_nodes=1, propulsive_efficiency=0.6, system_load_power=5.0)
    prob.set_val("D", 1.0, units="N")
    prob.set_val("v", 5.0, units="m/s")
    prob.set_val("P_solar", 50.0, units="W")
    prob.set_val("E", 0.1 * BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    P_propulsion_expected = 1.0 * 5.0 / 0.6
    P_out_expected = P_propulsion_expected + 5.0
    assert prob.get_val("E_dot", units="W")[0] == pytest.approx(50.0 - P_out_expected, rel=1e-6)


def test_energy_balance_discharge_never_limited_even_above_capacity():
    """A descarga nunca e limitada, mesmo com a energia hipoteticamente acima da capacidade."""
    prob = _build_energy_problem(num_nodes=1, propulsive_efficiency=0.6, system_load_power=5.0)
    prob.set_val("D", 5.0, units="N")
    prob.set_val("v", 9.0, units="m/s")
    prob.set_val("P_solar", 0.0, units="W")
    prob.set_val("E", 1.1 * BATTERY_CAPACITY_J, units="J")
    prob.run_model()

    P_propulsion_expected = 5.0 * 9.0 / 0.6
    P_out_expected = P_propulsion_expected + 5.0
    assert prob.get_val("E_dot", units="W")[0] == pytest.approx(0.0 - P_out_expected, rel=1e-6)


LOITER_ODE_BATTERY_CAPACITY_J = 335664.0  # 93.24 W*h do LEEUAV, convertidos para J


def _build_loiter_ode_problem(num_nodes=2):
    prob = om.Problem()
    prob.model.add_subsystem(
        "loiter",
        LoiterODE(
            num_nodes=num_nodes,
            mass=6.0,
            wing_area=1.67,
            cd0=0.02,
            induced_drag_factor_k=0.025,
            air_density=1.15,
            propulsive_efficiency=0.559,
            system_load_power=5.0,
            battery_capacity_energy=LOITER_ODE_BATTERY_CAPACITY_J,
            panel_area=0.80,
            harvest_efficiency=0.165,
            day_of_year=172,
            latitude=40.33,
            linke_turbidity=3.0,
            clearness_index=1.0,
        ),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)
    return prob


def test_level_flight_cl_gives_lift_equal_to_weight():
    """Voo nivelado exato: para v e h dados, a sustentacao calculada iguala o peso.

    Testa LevelFlightCLComp isolado, encadeado com AeroComp, sem passar
    pelo LoiterODE completo, para isolar a propriedade central: a sustentacao ja nao depende de nenhuma restricao de trajeto,
    e uma consequencia direta do CL calculado.
    """
    from src.physics.aero import AeroComp

    mass = 6.0
    wing_area = 1.67
    air_density = 1.15
    gravity = 9.80665

    prob = om.Problem()
    prob.model.add_subsystem(
        "level_flight",
        LevelFlightCLComp(num_nodes=3, mass=mass, wing_area=wing_area, air_density=air_density, gravity=gravity),
        promotes=["*"],
    )
    prob.model.add_subsystem(
        "aero",
        AeroComp(
            num_nodes=3,
            wing_area=wing_area,
            cd0=0.02,
            induced_drag_factor_k=0.025,
            air_density=air_density,
            mass=mass,
            gravity=gravity,
        ),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)

    # Alturas diferentes nao entram nesta cadeia, so a velocidade determina o CL
    # de equilibrio, ver a nota de cabecalho de src/ode/loiter_ode.py, por isso
    # nao ha entrada h aqui, testada em h nenhuma altera o resultado.
    prob.set_val("v", [6.5, 9.0, 15.0], units="m/s")
    prob.run_model()

    weight = mass * gravity
    L = prob.get_val("L", units="N")
    assert L == pytest.approx(weight, rel=1e-9)
    assert prob.get_val("load_factor") == pytest.approx(1.0, rel=1e-9)


def test_level_flight_cl_partials_match_complex_step():
    prob = om.Problem()
    prob.model.add_subsystem(
        "level_flight",
        LevelFlightCLComp(num_nodes=3, mass=6.0, wing_area=1.67, air_density=1.15, gravity=9.80665),
        promotes=["*"],
    )
    prob.setup(force_alloc_complex=True)
    prob.set_val("v", [6.5, 9.0, 15.0], units="m/s")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)


def test_loiter_ode_charges_at_noon_and_discharges_at_night():
    prob = _build_loiter_ode_problem(num_nodes=2)

    v_loiter = 9.0

    prob.set_val("t", [12.0, 0.0], units="h")
    prob.set_val("h", [1000.0, 1000.0], units="m")
    prob.set_val("v", [v_loiter, v_loiter], units="m/s")
    prob.set_val("E", [0.5 * LOITER_ODE_BATTERY_CAPACITY_J, 0.5 * LOITER_ODE_BATTERY_CAPACITY_J], units="J")
    prob.run_model()

    load_factor = prob.get_val("load_factor")
    E_dot = prob.get_val("E_dot", units="W")
    P_solar = prob.get_val("P_solar", units="W")

    # Sustentacao equilibra o peso, por construcao do CL de voo nivelado.
    assert load_factor[0] == pytest.approx(1.0, rel=1e-6)
    assert load_factor[1] == pytest.approx(1.0, rel=1e-6)

    assert P_solar[1] == pytest.approx(0.0, abs=1e-9)  # meia-noite, sol abaixo do horizonte
    assert P_solar[0] > 0.0  # meio-dia, sol disponivel

    # A meio-dia a potencia solar reduz o consumo liquido face a meia-noite,
    # onde nao ha qualquer contribuicao solar.
    assert E_dot[0] > E_dot[1]


def test_loiter_ode_partials_match_complex_step():
    prob = _build_loiter_ode_problem(num_nodes=3)

    v_loiter = 9.0

    prob.set_val("t", [6.0, 12.0, 18.0], units="h")
    prob.set_val("h", [800.0, 1000.0, 1200.0], units="m")
    prob.set_val("v", [v_loiter, v_loiter + 1.0, v_loiter - 1.0], units="m/s")
    # O segundo no, ao meio-dia, fica dentro da transicao suave perto da
    # capacidade, para exercitar a derivada nao nula de a(E) tambem no
    # grupo completo, nao so no componente isolado de balanco de energia.
    prob.set_val(
        "E",
        [0.5 * LOITER_ODE_BATTERY_CAPACITY_J, 0.999 * LOITER_ODE_BATTERY_CAPACITY_J, 0.3 * LOITER_ODE_BATTERY_CAPACITY_J],
        units="J",
    )
    prob.run_model()

    # level_flight, aero e energy_balance tem derivadas analiticas,
    # verificadas por complex step. O subsistema solar ja usa complex step
    # internamente, ver a nota em SolarPowerComp, por isso e verificado por
    # diferencas finitas em vez de complex step, um metodo independente do
    # que usa para calcular as suas proprias derivadas.
    data = prob.check_partials(
        method="cs", out_stream=None, includes=["*.level_flight", "*.aero", "*.energy_balance"]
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

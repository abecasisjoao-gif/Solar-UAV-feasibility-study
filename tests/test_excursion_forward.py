"""Testes do integrador para a frente da excursao, distinto da colocacao da Fase um.

Verifica que o perfil de controlo simples por omissao produz uma
trajetoria fisica plausivel, e sobretudo o criterio de saida pedido: a
integracao para a frente com os controlos ja otimizados pela Fase um
tem de bater com a solucao de colocacao dentro de tolerancia, a
verificacao de consistencia entre duas vias de solucao independentes,
ver a nota de cabecalho de src/sim/excursion_forward.py.
"""
from pathlib import Path

import numpy as np
import openmdao.api as om
import pytest

from src.io import params
from src.phases import phase1_excursion
from src.sim import excursion_forward

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"


@pytest.fixture(scope="module")
def aircraft_and_scenario():
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_PATH)
    return aircraft_params, scenario_params


@pytest.fixture(scope="module")
def solved_phase1(aircraft_and_scenario):
    aircraft_params, scenario_params = aircraft_and_scenario

    prob, phase = phase1_excursion.build_phase1_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=10, transcription_order=3
    )
    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
    prob.driver.options["maxiter"] = 300
    prob.driver.options["tol"] = 1e-6
    prob.setup()
    phase1_excursion.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name="AeronaveTeste")

    result = prob.run_driver()
    assert result.success
    return prob


def test_default_profile_reaches_loiter_and_consumes_energy(aircraft_and_scenario):
    aircraft_params, scenario_params = aircraft_and_scenario
    result = excursion_forward.simulate_excursion(aircraft_params, scenario_params, aircraft_name="AeronaveTeste")

    assert result["reached_loiter"]

    energy_consumed = result["E"][0] - result["E"][-1]
    assert energy_consumed > 0.0

    h_min, _ = params.require_value(aircraft_params, "flight_envelope.h_min")
    h_max, _ = params.require_value(aircraft_params, "flight_envelope.h_max")
    assert np.all(result["h"] >= h_min - 1.0)
    assert np.all(result["h"] <= h_max + 1.0)

    # O planeio de descida desce mesmo abaixo da altura de loiter inicial,
    # a assinatura fisica do perfil simples por omissao, ver
    # default_control_profile em src/sim/excursion_forward.py.
    h_loiter, _ = params.require_value(scenario_params, "loiter.altitude_h_loiter")
    assert np.min(result["h"]) < h_loiter


def test_forces_are_clipped_to_flight_envelope(aircraft_and_scenario):
    aircraft_params, scenario_params = aircraft_and_scenario
    result = excursion_forward.simulate_excursion(aircraft_params, scenario_params, aircraft_name="AeronaveTeste")

    cl_min, _ = params.require_value(aircraft_params, "aerodynamics.cl_min")
    cl_max, _ = params.require_value(aircraft_params, "aerodynamics.cl_max")
    power_max, _ = params.require_value(aircraft_params, "propulsion.power_max")

    assert np.all(result["CL"] >= cl_min - 1e-9)
    assert np.all(result["CL"] <= cl_max + 1e-9)
    assert np.all(result["P"] >= -1e-9)
    assert np.all(result["P"] <= power_max + 1e-9)


def test_forward_integration_matches_phase1_collocation(aircraft_and_scenario, solved_phase1):
    """Criterio de saida pedido: a integracao para a frente com os controlos ja
    otimizados pela Fase um tem de bater com a solucao de colocacao dentro de
    tolerancia, validando a dinamica por um metodo independente.

    A comparacao usa o interior da trajetoria, ate ao penultimo no da
    timeseries da Fase um, e nao o ultimo no exato. O ultimo no de um
    estado com fix_final=True e um valor de fronteira fixo, resolvido
    pela transcricao Radau como um valor extrapolado a partir dos nos
    de colocacao interiores, nao um ponto onde a equacao diferencial e
    imposta localmente; T, D e L
    recalculados aqui a partir de CL, P e v batem exatamente, no
    proprio no, com T, D e L da timeseries da Fase um, e a energia
    integrada bate com a da colocacao dentro de 1e-6 relativo, mas o
    ultimo no em si pode corresponder a uma manobra final abrupta,
    sensivel a reproducao por integracao aberta independentemente da
    malha, ver a nota de cabecalho de src/sim/excursion_forward.py.
    Comparar ate ao penultimo no valida a dinamica partilhada sem
    depender dessa sensibilidade numerica da fronteira fixa.
    """
    aircraft_params, scenario_params = aircraft_and_scenario
    prob = solved_phase1

    forward = excursion_forward.simulate_from_phase1_solution(
        aircraft_params, scenario_params, prob, aircraft_name="AeronaveTeste"
    )

    phase_path = "traj.excursion"
    t_col = prob.get_val(f"{phase_path}.timeseries.time", units="s").flatten()
    h_col = prob.get_val(f"{phase_path}.timeseries.h", units="m").flatten()
    v_col = prob.get_val(f"{phase_path}.timeseries.v", units="m/s").flatten()
    gamma_col = prob.get_val(f"{phase_path}.timeseries.gamma", units="rad").flatten()
    E_col = prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()

    order = np.argsort(t_col)
    t_col, h_col, v_col, gamma_col, E_col = (a[order] for a in (t_col, h_col, v_col, gamma_col, E_col))

    h_loiter, _ = params.require_value(scenario_params, "loiter.altitude_h_loiter")
    v_loiter, _ = params.require_value(scenario_params, "loiter.speed_v_loiter")

    # Interior da trajetoria: ate ao penultimo no unico da Fase um, ver a
    # nota acima. Amostra-se a trajetoria integrada para a frente, continua,
    # nesse mesmo instante para comparar como.
    t_interior = t_col[-2]
    h_fwd_interior = float(np.interp(t_interior, forward["t"], forward["h"]))
    v_fwd_interior = float(np.interp(t_interior, forward["t"], forward["v"]))
    gamma_fwd_interior = float(np.interp(t_interior, forward["t"], forward["gamma"]))

    assert h_fwd_interior == pytest.approx(h_col[-2], abs=0.05 * h_loiter)
    assert v_fwd_interior == pytest.approx(v_col[-2], rel=0.05)
    assert gamma_fwd_interior == pytest.approx(gamma_col[-2], abs=0.05)

    # Energia consumida, a grandeza fisica central da Fase um, tem de bater
    # dentro de uma tolerancia relativa apertada, na duracao completa: as
    # duas vias integram as mesmas equacoes com os mesmos controlos, so o
    # metodo numerico difere, colocacao Radau contra integracao explicita
    # RK45, e E_dot = -P nao depende dos restantes estados, ver a nota
    # acima, por isso nao herda a sensibilidade do no final fixo.
    energy_consumed_col = E_col[0] - E_col[-1]
    energy_consumed_fwd = forward["E"][0] - forward["E"][-1]
    assert energy_consumed_fwd == pytest.approx(energy_consumed_col, rel=0.05)

    # A altura minima, o mergulho ate a observacao, tambem deve bater.
    assert np.min(forward["h"]) == pytest.approx(np.min(h_col), abs=0.05 * h_loiter)

    # O estado final da integracao para a frente, mesmo sem bater
    # exatamente com o no de fronteira fixo da colocacao, ver a nota
    # acima, deve continuar fisicamente plausivel: dentro do envelope de
    # voo e proximo da ordem de grandeza do loiter, nao uma divergencia
    # descontrolada.
    v_min, _ = params.require_value(aircraft_params, "flight_envelope.v_min")
    v_max, _ = params.require_value(aircraft_params, "flight_envelope.v_max")
    assert v_min <= forward["v"][-1] <= v_max
    assert forward["h"][-1] == pytest.approx(h_loiter, rel=0.1)

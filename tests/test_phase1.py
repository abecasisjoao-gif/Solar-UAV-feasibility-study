"""Testes de montagem e convergencia da Fase um.

Usa ficheiros sinteticos, tests/fixtures/aircraft_test.yaml e
tests/fixtures/scenario_test.yaml, com todos os campos preenchidos e
com margem folgada face aos limites da aeronave, para que o problema de
otimizacao fique completamente definido e comodamente viavel,
independentemente dos campos PROVISORIO dos ficheiros reais em
config/aircraft. Verifica que a Fase um converge com o
ScipyOptimizeDriver, SLSQP, que as condicoes de fronteira e a condicao
de observacao sao respeitadas, e que a re-subida apos a observacao e o
termo de custo dominante, o criterio de saida pedido para a validacao
da Fase um.

Nota sobre x: por causa de x_dot = v cos(gamma), com gamma limitado a
um intervalo realista, x e a distancia percorrida ao longo da
trajetoria e nao a posicao com sinal no referencial de terra, ver a
nota no topo de src/phases/phase1_excursion.py. Por isso o valor final
de x numa excursao ida e volta e 2r, e nao zero.
"""
from pathlib import Path

import numpy as np
import openmdao.api as om
import pytest

from src.io import params
from src.phases import phase1_excursion

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"


@pytest.fixture(scope="module")
def solved_phase1():
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_PATH)

    prob, phase = phase1_excursion.build_phase1_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=10, transcription_order=3
    )

    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
    prob.driver.options["maxiter"] = 300
    prob.driver.options["tol"] = 1e-6

    prob.setup()
    phase1_excursion.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name="AeronaveTeste")

    result = prob.run_driver()

    return prob, result, aircraft_params, scenario_params


def test_phase1_converges(solved_phase1):
    _, result, _, _ = solved_phase1
    assert result.success


def test_phase1_boundary_conditions(solved_phase1):
    prob, _, _, scenario_params = solved_phase1
    phase_path = "traj.excursion"

    x = prob.get_val(f"{phase_path}.timeseries.x", units="m").flatten()
    h = prob.get_val(f"{phase_path}.timeseries.h", units="m").flatten()
    v = prob.get_val(f"{phase_path}.timeseries.v", units="m/s").flatten()
    gamma = prob.get_val(f"{phase_path}.timeseries.gamma", units="rad").flatten()

    h_loiter, _ = params.require_value(scenario_params, "loiter.altitude_h_loiter")
    v_loiter, _ = params.require_value(scenario_params, "loiter.speed_v_loiter")
    r, _ = params.require_value(scenario_params, "excursion.radius_r")

    assert x[0] == pytest.approx(0.0, abs=1e-3)
    assert x[-1] == pytest.approx(2.0 * r, abs=1e-2)
    assert h[0] == pytest.approx(h_loiter, abs=1e-2)
    assert h[-1] == pytest.approx(h_loiter, abs=1e-2)
    assert v[0] == pytest.approx(v_loiter, abs=1e-2)
    assert v[-1] == pytest.approx(v_loiter, abs=1e-2)
    assert gamma[0] == pytest.approx(0.0, abs=1e-3)
    assert gamma[-1] == pytest.approx(0.0, abs=1e-3)


def test_phase1_observation_condition(solved_phase1):
    prob, _, _, scenario_params = solved_phase1
    phase_path = "traj.excursion"

    x = prob.get_val(f"{phase_path}.timeseries.x", units="m").flatten()
    h = prob.get_val(f"{phase_path}.timeseries.h", units="m").flatten()

    r, _ = params.require_value(scenario_params, "excursion.radius_r")
    h_obs, _ = params.require_value(scenario_params, "excursion.observation_altitude_h_obs")

    mid_idx = len(x) // 2
    assert x[mid_idx] == pytest.approx(r, rel=1e-3)
    assert h[mid_idx] <= h_obs + 1e-2


def test_phase1_reserve_energy_respected(solved_phase1):
    prob, _, aircraft_params, _ = solved_phase1
    phase_path = "traj.excursion"

    E = prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()
    E_res, _ = params.require_value(aircraft_params, "battery.reserve_energy_e_res")

    assert np.all(E >= E_res - 1.0)


def test_phase1_climb_after_observation_dominates_cost(solved_phase1):
    """A re-subida do ponto de observacao ate ao loiter e o termo de custo dominante.

    Compara a energia eletrica consumida na primeira metade da excursao,
    que inclui a descida ate a altura de observacao, com a segunda
    metade, que inclui a re-subida ate a altura de loiter. Por
    conservacao de energia, subir custa mais do que descer recupera, e a
    segunda metade deve consumir mais energia eletrica do que a primeira.
    """
    prob, _, _, _ = solved_phase1
    phase_path = "traj.excursion"

    t = prob.get_val(f"{phase_path}.timeseries.time", units="s").flatten()
    P = prob.get_val(f"{phase_path}.timeseries.P", units="W").flatten()

    mid_idx = len(t) // 2

    energy_outbound = np.trapezoid(P[: mid_idx + 1], t[: mid_idx + 1])
    energy_return = np.trapezoid(P[mid_idx:], t[mid_idx:])

    assert energy_return > energy_outbound

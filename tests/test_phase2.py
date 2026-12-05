"""Testes de montagem e convergencia da Fase dois, loiter com balanco solar.

Usa os mesmos ficheiros sinteticos da Fase um, tests/fixtures/, com
margem folgada face aos limites da aeronave, para que a convergencia nao
dependa dos campos PROVISORIO dos ficheiros reais nem de um ajuste fino
perto da fronteira de viabilidade, seguindo o mesmo padrao de
tests/test_phase1.py. A Fase dois so foi implementada depois de a Fase
zero validar a autonomia do LEEUAV, ver tests/test_phase0.py.

Alem dos testes sinteticos, ha tambem um teste de convergencia com
aeronave e cenario reais, ver test_phase2_converges_in_summer_condition
mais abaixo, usando o AtlantikSolar em vez do LEEUAV. O LEEUAV tem uma
bateria de cerca de 93 W*h, pequena de mais para sustentar voo noturno
continuo, a Fase zero ja confirma uma autonomia de apenas 7.5 a 10 horas
para essa aeronave, nao voo persistente, ver tests/test_phase0.py. Por
isso a restricao de reserva minima da Fase dois, energia sempre acima da
reserva, e inviavel para o LEEUAV num loiter de vinte e
quatro horas, por uma margem larga, o deficit noturno ronda 1.8 MJ contra
uma margem utilizavel de cerca de 268 kJ acima da reserva, verificado
manualmente. Nenhuma reformulacao do problema
resolve uma inviabilidade fisica real, so o AtlantikSolar, com bateria de
720 W*h, e a plataforma em que o loiter solar de vinte e quatro horas e
uma pergunta com resposta viavel, coerente com ser a plataforma de
referencia primaria do estudo de viabilidade, ver o README.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openmdao.api as om
import pytest

from src.io import params
from src.phases import phase2_loiter_solar

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_TEST_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"

ATLANTIKSOLAR_PATH = ROOT / "config" / "aircraft" / "atlantiksolar.yaml"
LOITER_VERAO_PATH = ROOT / "config" / "scenario" / "loiter_verao.yaml"

# Mesmo kc ilustrativo de ceu real usado em src/run.py, para comparar com o
# limite otimista de ceu limpo, kc igual a um.
REALISTIC_CLEARNESS_INDEX = 0.6


def _test_aircraft():
    """Aeronave sintetica com reserva mais baixa: com a noite inteira na janela,
    a reserva do ficheiro partilhado deixa de ser fisicamente cumprivel."""
    p = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    p["battery"]["reserve_energy_e_res"]["value"] = 100000.0
    return p


@pytest.fixture(scope="module")
def solved_phase2():
    aircraft_params = _test_aircraft()
    scenario_params = params.load_scenario_params(SCENARIO_TEST_PATH)

    prob, phase = phase2_loiter_solar.build_phase2_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=10, transcription_order=3
    )

    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
    prob.driver.options["maxiter"] = 300
    prob.driver.options["tol"] = 1e-6

    prob.setup()
    phase2_loiter_solar.set_initial_guess(
        prob, phase, aircraft_params, scenario_params, aircraft_name="AeronaveTeste"
    )

    result = prob.run_driver()

    return prob, result, aircraft_params, scenario_params


def test_phase2_converges(solved_phase2):
    _, result, _, _ = solved_phase2
    assert result.success


def test_phase2_load_factor_near_level_flight(solved_phase2):
    prob, _, _, _ = solved_phase2
    phase_path = "traj.loiter"
    load_factor = prob.get_val(f"{phase_path}.timeseries.load_factor").flatten()
    assert load_factor == pytest.approx(1.0, abs=0.02)


def test_phase2_respects_box_limits(solved_phase2):
    prob, _, aircraft_params, _ = solved_phase2
    phase_path = "traj.loiter"

    v = prob.get_val(f"{phase_path}.timeseries.v", units="m/s").flatten()
    CL = prob.get_val(f"{phase_path}.timeseries.CL").flatten()
    h = prob.get_val(f"{phase_path}.parameters:h", units="m").flatten()

    v_min, _ = params.require_value(aircraft_params, "flight_envelope.v_min")
    v_max, _ = params.require_value(aircraft_params, "flight_envelope.v_max")
    cl_min, _ = params.require_value(aircraft_params, "aerodynamics.cl_min")
    cl_max, _ = params.require_value(aircraft_params, "aerodynamics.cl_max")
    h_min, _ = params.require_value(aircraft_params, "flight_envelope.h_min")
    h_max, _ = params.require_value(aircraft_params, "flight_envelope.h_max")

    assert np.all(v >= v_min - 1e-6) and np.all(v <= v_max + 1e-6)
    assert np.all(CL >= cl_min - 1e-6) and np.all(CL <= cl_max + 1e-6)
    assert np.all(h >= h_min - 1e-6) and np.all(h <= h_max + 1e-6)


def test_phase2_energy_never_below_reserve(solved_phase2):
    prob, _, aircraft_params, _ = solved_phase2
    phase_path = "traj.loiter"

    E = prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()
    E_res, _ = params.require_value(aircraft_params, "battery.reserve_energy_e_res")

    assert np.all(E >= E_res - 1.0)


def test_phase2_solar_power_matches_night_and_day(solved_phase2):
    prob, _, _, _ = solved_phase2
    phase_path = "traj.loiter"

    P_solar = prob.get_val(f"{phase_path}.timeseries.P_solar", units="W").flatten()
    assert np.any(P_solar > 0.0)
    assert np.any(P_solar == 0.0)


def test_phase2_clearness_index_override_reduces_final_energy():
    """Um kc real, menor do que um, nunca deve dar mais energia do que o ceu limpo.

    Verifica a nota de ceu limpo como limite otimista e ceu real como
    numero defensavel, pedida no relatorio final, comparando os dois
    resultados sem re-otimizar, so avaliando o modelo, run_model, no
    mesmo ponto de partida.
    """
    aircraft_params = _test_aircraft()
    scenario_params = params.load_scenario_params(SCENARIO_TEST_PATH)

    prob_clear, phase_clear = phase2_loiter_solar.build_phase2_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=6, clearness_index=1.0
    )
    prob_clear.setup()
    phase2_loiter_solar.set_initial_guess(
        prob_clear, phase_clear, aircraft_params, scenario_params, aircraft_name="AeronaveTeste"
    )
    prob_clear.run_model()

    prob_real, phase_real = phase2_loiter_solar.build_phase2_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=6, clearness_index=0.6
    )
    prob_real.setup()
    phase2_loiter_solar.set_initial_guess(
        prob_real, phase_real, aircraft_params, scenario_params, aircraft_name="AeronaveTeste"
    )
    prob_real.run_model()

    P_solar_clear = prob_clear.get_val("traj.loiter.timeseries.P_solar", units="W").flatten()
    P_solar_real = prob_real.get_val("traj.loiter.timeseries.P_solar", units="W").flatten()

    assert np.all(P_solar_real <= P_solar_clear + 1e-9)
    assert np.sum(P_solar_real) < np.sum(P_solar_clear)


@pytest.mark.parametrize("clearness_index", [1.0, REALISTIC_CLEARNESS_INDEX])
def test_phase2_converges_in_summer_condition_real_aircraft(clearness_index):
    """A Fase dois converge, modo de saida 0 do SLSQP, com aeronave e cenario reais.

    AtlantikSolar, bateria de 720 W*h, e o cenario loiter_verao, solsticio
    de verao, ver a nota de cabecalho do modulo sobre porque o LEEUAV nao
    serve para este teste, a sua bateria de 93 W*h e pequena de mais para
    sustentar voo noturno continuo, tornando a restricao de reserva
    minima da Fase dois inviavel nesse loiter de vinte e
    quatro horas. Corre para ceu limpo, kc igual a um, o limite otimista,
    e para o kc real ilustrativo usado em src/run.py.

    Com voo nivelado exato e objetivo sem saturacao, a falha original do
    SLSQP, derivada direcional positiva, modo de saida 8, ja estava
    resolvida. Faltava a segunda causa de raiz, a altura de loiter como
    variavel de otimizacao: com painel horizontal, tanto a potencia solar
    como a potencia de voo aumentam com a altitude, o compromisso favorece
    sempre subir, por isso a altura otima era sempre o teto do envelope, e
    o SLSQP esgotava o limite de iteracoes sem convergir, modo de saida
    nove, ver a nota de cabecalho de src/phases/phase2_loiter_solar.py.
    Com a altura fixa, vinda do cenario, o unico grau de liberdade e o
    perfil de velocidade, um sub-problema bem posto que converge em poucas
    iteracoes, verificado tanto por result.success e result.exit_status,
    como pelo proprio status bruto devolvido pelo SciPy, que e zero
    apenas quando o SLSQP converge por modo de saida 0.
    """
    aircraft_params = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    scenario_params = params.load_scenario_params(LOITER_VERAO_PATH)

    prob, phase = phase2_loiter_solar.build_phase2_problem(
        aircraft_params,
        scenario_params,
        aircraft_name="AtlantikSolar",
        num_segments=10,
        transcription_order=3,
        clearness_index=clearness_index,
    )
    prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
    prob.driver.options["maxiter"] = 300
    prob.driver.options["tol"] = 1e-6

    prob.setup()
    phase2_loiter_solar.set_initial_guess(
        prob, phase, aircraft_params, scenario_params, aircraft_name="AtlantikSolar"
    )

    result = prob.run_driver()

    assert result.success
    assert result.exit_status == "SUCCESS"
    # Modo de saida bruto do SLSQP, zero e o unico modo que o SciPy marca
    # como sucesso, ver a nota acima sobre a falha por limite de
    # iteracoes, modo de saida nove, quando a altura era livre.
    assert prob.driver._scipy_optimize_result.status == 0

    h = prob.get_val("traj.loiter.parameters:h", units="m").flatten()
    altitude_h_loiter, _ = params.require_value(scenario_params, "loiter.altitude_h_loiter")
    assert h == pytest.approx(altitude_h_loiter)


def test_window_covers_whole_night():
    """A janela comeca ao meio-dia solar, para a noite ficar inteira dentro dela."""
    ac = params.load_aircraft_params(ROOT / "config" / "aircraft" / "atlantiksolar.yaml")
    sc = params.load_scenario_params(ROOT / "config" / "scenario" / "loiter_verao.yaml")
    prob, phase = phase2_loiter_solar.build_phase2_problem(ac, sc, num_segments=10)
    prob.setup()
    phase2_loiter_solar.set_initial_guess(prob, phase, ac, sc)
    prob.run_model()
    t = prob.get_val("traj.loiter.timeseries.time", units="h")
    assert float(t.min()) == pytest.approx(12.0)
    assert float(t.max()) == pytest.approx(36.0)

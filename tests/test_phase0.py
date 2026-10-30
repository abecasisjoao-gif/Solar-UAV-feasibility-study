"""Testes da Fase zero, validacao do modelo solar contra grandezas de referencia.

Verifica primeiro que o problema monta e corre sem erro com o ficheiro
de aeronave sintetico, rapido e sem depender dos campos PROVISORIO dos
ficheiros reais. Depois, com o LEEUAV real no cenario validacao_parada,
verifica que o pico de irradiancia e a irradiacao diaria do modelo solar
se aproximam dos valores de referencia verificados de forma
independente, o novo criterio de validacao, ver a nota de cabecalho de
src/phases/phase0_reproduce.py sobre a mudanca de alvo, em vez da
autonomia maxima limitada por armazenamento da Parada, que fica so como
valor informativo no relatorio.

Estes testes de validacao correm a integracao completa de vinte e
quatro horas para varios instantes de descolagem candidatos, ver
find_best_launch_time em src/phases/phase0_reproduce.py, por isso
demoram alguns segundos mais do que os restantes testes do repositorio.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openmdao.api as om
import pytest

from src.io import params
from src.phases import phase0_reproduce as phase0

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_TEST_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"

LEEUAV_PATH = ROOT / "config" / "aircraft" / "leeuav.yaml"
SCENARIO_VALIDACAO_PARADA_PATH = ROOT / "config" / "scenario" / "validacao_parada.yaml"

# Margem de validacao dos alvos de irradiancia e irradiacao, cinco por cento, ver a
# nota de cabecalho do modulo e os testes equivalentes em tests/test_solar.py.
VALIDATION_TOLERANCE_RELATIVE = 0.05


def test_phase0_problem_runs_with_synthetic_aircraft():
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_TEST_PATH)

    prob, traj, phase = phase0.build_phase0_problem(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_segments=6
    )
    prob.setup()
    phase0.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name="AeronaveTeste")
    prob.run_model()

    phase_path = f"{phase0.TRAJECTORY_NAME}.{phase0.PHASE_NAME}"
    load_factor = prob.get_val(f"{phase_path}.timeseries.load_factor").flatten()
    assert load_factor == pytest.approx(1.0, rel=1e-3)


def test_phase0_solar_power_zero_at_night_positive_at_day_synthetic():
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_TEST_PATH)

    t, E, P_solar, P_out, G = phase0._simulate_from_launch_time(
        aircraft_params, scenario_params, t_initial_h=0.0, aircraft_name="AeronaveTeste", num_segments=6
    )
    assert np.any(P_solar > 0.0)
    assert np.any(P_solar == 0.0)


@pytest.fixture(scope="module")
def leeuav_march_report():
    aircraft_params = params.load_aircraft_params(LEEUAV_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_VALIDACAO_PARADA_PATH)
    return phase0.simulate_and_report(aircraft_params, scenario_params, aircraft_name="LEEUAV")


def test_phase0_peak_irradiance_matches_reference_within_tolerance(leeuav_march_report):
    report = leeuav_march_report
    reference = report["peak_irradiance_reference_w_m2"]
    assert reference is not None

    relative_error = abs(report["peak_irradiance_w_m2"] - reference) / reference
    assert relative_error <= VALIDATION_TOLERANCE_RELATIVE


def test_phase0_daily_irradiation_matches_reference_within_tolerance(leeuav_march_report):
    report = leeuav_march_report
    reference = report["daily_irradiation_reference_kwh_m2"]
    assert reference is not None

    relative_error = abs(report["daily_irradiation_kwh_m2"] - reference) / reference
    assert relative_error <= VALIDATION_TOLERANCE_RELATIVE


def test_phase0_endurance_simulated_is_informative_only(leeuav_march_report):
    """A autonomia simulada continua calculada, mas so como valor informativo.

    Ver a nota de cabecalho do modulo, a sua definicao, tempo maximo no
    ar a partir de uma descolagem ao amanhecer, difere da autonomia
    maxima limitada por armazenamento da Parada, por isso este teste so
    confirma que o campo existe e e fisicamente plausivel, positivo,
    nao que se aproxima das 7.5 horas publicadas.
    """
    report = leeuav_march_report
    assert report["endurance_simulated_h"] is None or report["endurance_simulated_h"] > 0.0


def test_phase0_daily_balance_is_internally_consistent(leeuav_march_report):
    report = leeuav_march_report
    net = report["daily_solar_energy_j"] - report["daily_consumed_energy_j"]
    assert net == pytest.approx(report["daily_net_energy_j"], rel=1e-6)


def test_phase0_battery_never_goes_below_reserve_before_endurance_limit(leeuav_march_report):
    report = leeuav_march_report
    launch_h = report["launch_time_h"]
    endurance_h = report["endurance_simulated_h"]
    t = report["time_h"]
    E = report["battery_energy_j"]

    before_limit = t <= (launch_h + endurance_h - 0.05)
    assert np.all(E[before_limit] >= report["reserve_energy_j"] - 1.0)

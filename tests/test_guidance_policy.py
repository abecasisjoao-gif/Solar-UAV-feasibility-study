"""Testes do Bloco B, politica de guiamento energetico-consciente em laco fechado.

Ver src/sim/guidance_policy.py. Cobrem: a velocidade de potencia minima e a
trajetoria de energia requerida; o nulo honesto no caso nominal, a politica
em laco fechado nao ganha nada sobre o plano ingenuo quando a previsao
acerta; o valor da politica sob erro de previsao, mantem a persistencia
onde o plano de velocidade fixa a perde; a garantia estrutural de que a lei
nunca escolhe velocidade acima de v_loiter, nao pode exportar o excedente
das horas de saturacao; e o comportamento no defice fisico real do LEEUAV.

Os testes usam os YAML reais, com integracoes de balanco de energia em
Python puro, rapidas, sem OpenMDAO.
"""
from pathlib import Path

import numpy as np
import pytest

from src.io import params
from src.sim import guidance_policy as gp

ROOT = Path(__file__).resolve().parent.parent
ATLANTIKSOLAR = ROOT / "config" / "aircraft" / "atlantiksolar.yaml"
LEEUAV = ROOT / "config" / "aircraft" / "leeuav.yaml"
LOITER_VERAO = ROOT / "config" / "scenario" / "loiter_verao.yaml"
EQUINOCIO_MARCO = ROOT / "config" / "scenario" / "equinocio_marco.yaml"

DT_S = 60.0  # passo mais grosso nos testes, suficiente para o balanco de energia


@pytest.fixture(scope="module")
def atlantik():
    return params.load_aircraft_params(ATLANTIKSOLAR)


@pytest.fixture(scope="module")
def leeuav():
    return params.load_aircraft_params(LEEUAV)


@pytest.fixture(scope="module")
def verao():
    return params.load_scenario_params(LOITER_VERAO)


@pytest.fixture(scope="module")
def marco():
    return params.load_scenario_params(EQUINOCIO_MARCO)


# ---------------------------------------------------------------------------
# Fisica de apoio.
# ---------------------------------------------------------------------------


def test_min_power_airspeed_within_envelope_and_cheapest(atlantik):
    """v_mp fica no envelope e nenhuma velocidade admissivel consome menos potencia."""
    ac = gp._aircraft_constants(atlantik, aircraft_name="AtlantikSolar")
    v_mp = gp.min_power_airspeed(ac)
    assert ac["v_min"] <= v_mp <= ac["v_max"]

    p_mp = gp._level_flight_power_w(ac, v_mp)[0]
    # Minimo achatado: tolerancia larga em W, o que interessa e que nenhuma
    # velocidade da grelha e apreciavelmente mais barata do que v_mp.
    for v in np.linspace(ac["v_min"], ac["v_max"], 40):
        assert gp._level_flight_power_w(ac, float(v))[0] >= p_mp - 1e-3


def test_required_energy_trajectory_floor_and_endpoint(atlantik, verao):
    """E_req termina exatamente na reserva, nunca desce abaixo dela, e tem um pico
    acima dela antes do fim: a energia que e preciso ter guardada para cobrir a
    noite que se aproxima. Nao e monotona, tem forma de banheira, cai a reserva
    de dia e sobe para cobrir a noite."""
    ac = gp._aircraft_constants(atlantik, aircraft_name="AtlantikSolar")
    sc = gp._scenario_constants(verao)
    harvest = 0.15  # valor qualquer, so escala P_solar, nao muda a forma do teste
    p_solar = gp._solar_power_fn(ac, sc, harvest, 1.0)

    t_grid = np.linspace(6.0, 30.0, 200)
    v_mp = gp.min_power_airspeed(ac)
    e_req = gp.required_energy_trajectory(ac, sc, p_solar, t_grid, v_mp)

    e_res = ac["reserve_energy_e_res"]
    assert e_req[-1] == pytest.approx(e_res)
    assert np.all(e_req >= e_res - 1e-6)
    assert e_req.max() > e_res + 1.0
    # o pico da necessidade cai antes do fim da janela, nao no ultimo no
    assert int(np.argmax(e_req)) < len(e_req) - 1


# ---------------------------------------------------------------------------
# Nulo honesto no caso nominal.
# ---------------------------------------------------------------------------


def test_nominal_case_closed_loop_matches_naive(atlantik, verao):
    """Previsao igual a realidade: a politica em laco fechado nao traz ganho de
    margem sobre o plano ingenuo de velocidade fixa. Nulo honesto."""
    closed = gp.simulate_closed_loop(
        atlantik, verao, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    naive = gp.simulate_constant_speed(
        atlantik, verao, closed["v_loiter_m_s"], aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert closed["feasible"] and naive["feasible"]
    # As duas margens minimas coincidem a menos de uma pequena tolerancia:
    # a politica so abranda se a margem cair, e no caso nominal com o
    # AtlantikSolar isso nao acontece.
    assert closed["min_energy_margin_j"] == pytest.approx(naive["min_energy_margin_j"], abs=2.0 * 3600.0)
    assert closed["daytime_surveillance_speed_fraction"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Valor da politica sob erro de previsao.
# ---------------------------------------------------------------------------


def test_closed_loop_preserves_feasibility_under_forecast_error(atlantik, marco):
    """Com o kc real muito abaixo do previsto, o plano de velocidade fixa viola a
    reserva e a politica em laco fechado mantem-se viavel, abrandando para v_mp."""
    closed = gp.simulate_closed_loop(
        atlantik, marco, forecast_kc=1.0, actual_kc=0.21, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    naive = gp.simulate_constant_speed(
        atlantik, marco, closed["v_loiter_m_s"], actual_kc=0.21, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert not naive["feasible"]
    assert closed["feasible"]
    # A politica abranda parte das horas de sol, mas mantem a maioria da vigilancia.
    assert 0.5 < closed["daytime_surveillance_speed_fraction"] < 1.0


def test_moderate_forecast_error_needs_no_closed_loop(atlantik, verao):
    """Erro de previsao moderado: o AtlantikSolar tem folga de energia que o
    absorve, os dois planos continuam viaveis e coincidem."""
    closed = gp.simulate_closed_loop(
        atlantik, verao, forecast_kc=1.0, actual_kc=0.6, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    naive = gp.simulate_constant_speed(
        atlantik, verao, closed["v_loiter_m_s"], actual_kc=0.6, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert closed["feasible"] and naive["feasible"]
    assert closed["daytime_surveillance_speed_fraction"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Garantias estruturais da lei.
# ---------------------------------------------------------------------------


def test_policy_never_exceeds_loiter_speed(atlantik, marco):
    """A lei so escolhe entre v_mp e v_loiter: por construcao nao pode exportar o
    excedente das horas de saturacao para velocidade extra."""
    closed = gp.simulate_closed_loop(
        atlantik, marco, forecast_kc=1.0, actual_kc=0.3, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert np.all(np.array(closed["v_m_s"]) <= closed["v_loiter_m_s"] + 1e-6)
    assert np.all(np.array(closed["v_m_s"]) >= closed["v_mp_m_s"] - 1e-6)


def test_no_chattering_in_nominal_run(atlantik, verao):
    """A histerese mantem o numero de comutacoes de modo baixo ao longo do dia."""
    closed = gp.simulate_closed_loop(atlantik, verao, aircraft_name="AtlantikSolar", dt_s=DT_S)
    assert closed["mode_switches"] <= 4


def test_discretionary_excursions_inhibited_only_under_stress(atlantik, verao, marco):
    """Em voo nominal folgado as excursoes discricionarias ficam sempre permitidas;
    sob stress de energia a politica inibe-as parte do tempo."""
    nominal = gp.simulate_closed_loop(atlantik, verao, aircraft_name="AtlantikSolar", dt_s=DT_S)
    stressed = gp.simulate_closed_loop(
        atlantik, marco, forecast_kc=1.0, actual_kc=0.21, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert nominal["discretionary_allowed_fraction"] == pytest.approx(1.0)
    assert stressed["discretionary_allowed_fraction"] < 1.0


# ---------------------------------------------------------------------------
# Defice fisico real.
# ---------------------------------------------------------------------------


def test_leeuav_deficit_is_physical_not_guidance(leeuav, verao):
    """O LEEUAV nao atravessa a noite em nenhum plano: defice de energia real. A
    politica reduz o defice abrandando para v_mp, mas nao o fecha."""
    closed = gp.simulate_closed_loop(leeuav, verao, aircraft_name="LEEUAV", dt_s=DT_S)
    naive = gp.simulate_constant_speed(
        leeuav, verao, closed["v_loiter_m_s"], aircraft_name="LEEUAV", dt_s=DT_S
    )
    assert not closed["feasible"]
    assert not naive["feasible"]
    assert closed["min_energy_margin_j"] > naive["min_energy_margin_j"]


def test_run_guidance_study_reports_honest_verdict(atlantik, marco):
    """A cadeia completa corre e classifica o caso de erro de previsao severo como
    aquele em que o laco fechado ganha valor."""
    study = gp.run_guidance_study(
        atlantik, marco, forecast_kc=1.0, actual_kc=0.21, aircraft_name="AtlantikSolar", dt_s=DT_S
    )
    assert study["closed_loop"]["feasible"]
    assert not study["fixed_loiter"]["feasible"]
    assert "ganha valor" in study["verdict"]

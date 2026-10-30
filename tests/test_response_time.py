"""Testes do Bloco D, tempo de resposta, ver src/sim/response_time.py.

Verifica o compromisso central do bloco: voar mais depressa encurta o
tempo de resposta mas gasta mais energia por excursao e reduz a
capacidade de excursoes noturnas, ver a nota de cabecalho do modulo.
Confirma tambem que o perfil de controlo de dash se reduz ao perfil por
omissao de src/sim/excursion_forward.py quando a velocidade de dash e a
de loiter, que os campos novos do cenario existem, e que o numero de
topo para o AtlantikSolar real cai numa banda plausivel.

Os testes que precisam da margem de persistencia diaria usam o
AtlantikSolar real com o cenario excursao_base, a mesma logica de
battery_sizing: e uma aeronave que atravessa mesmo a noite nalguma
folga, sem a qual a capacidade de excursoes noturnas ficaria sempre nula
e o compromisso nao teria como aparecer. Os testes puramente
geometricos usam os ficheiros sinteticos de tests/fixtures/.
"""
from pathlib import Path

import numpy as np
import pytest

from src.io import params
from src.sim import excursion_forward
from src.sim import response_time

ROOT = Path(__file__).resolve().parent.parent
ATLANTIKSOLAR_PATH = ROOT / "config" / "aircraft" / "atlantiksolar.yaml"
EXCURSAO_BASE_PATH = ROOT / "config" / "scenario" / "excursao_base.yaml"
LOITER_VERAO_PATH = ROOT / "config" / "scenario" / "loiter_verao.yaml"
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_TEST_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"


# ---------------------------------------------------------------------------
# Campos novos do cenario.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario_path", [EXCURSAO_BASE_PATH, LOITER_VERAO_PATH, SCENARIO_TEST_PATH])
def test_response_scenario_fields_present(scenario_path):
    """O bloco response existe em todos os cenarios que o Bloco D usa, com
    latencia de radio positiva em segundos e fracao de dash entre a
    velocidade de loiter e v_max, adimensional."""
    scenario = params.load_scenario_params(scenario_path)

    latency, latency_units = params.require_value(scenario, "response.command_latency_s")
    fraction, fraction_units = params.require_value(scenario, "response.dash_speed_fraction")

    assert latency_units == "s"
    assert latency > 0.0
    assert fraction_units is None  # dimensionless traduz para None em require_value
    assert 0.0 < fraction <= 1.0


# ---------------------------------------------------------------------------
# Geometria do transito, sem custo de simulacao solar.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fx_test_aircraft_and_scenario():
    return (
        params.load_aircraft_params(AIRCRAFT_TEST_PATH),
        params.load_scenario_params(SCENARIO_TEST_PATH),
    )


def test_transit_time_grows_with_radius(fx_test_aircraft_and_scenario):
    """t_transito tem de crescer de forma estrita com o raio de excursao: um
    alvo mais longe demora mais a alcancar."""
    aircraft_params, scenario_params = fx_test_aircraft_and_scenario

    rows = response_time.response_time_vs_radius(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", num_points=4
    )

    transit = [r["transit_time_s"] for r in rows]
    radii = [r["radius_r_m"] for r in rows]
    assert radii == sorted(radii)
    assert all(t_next > t_prev for t_prev, t_next in zip(transit, transit[1:]))
    # O tempo de resposta e a latencia de comando mais o transito, por isso
    # cresce da mesma forma.
    response_s = [r["response_time_s"] for r in rows]
    assert all(n > p for p, n in zip(response_s, response_s[1:]))


def test_transit_time_is_shorter_than_full_excursion(fx_test_aircraft_and_scenario):
    """Chegar sobre o alvo, x igual a r, acontece antes de a excursao inteira
    fechar, x igual a 2r: t_transito tem de ser menor que a duracao total."""
    aircraft_params, scenario_params = fx_test_aircraft_and_scenario

    ac = excursion_forward._aircraft_constants(aircraft_params, aircraft_name="AeronaveTeste")
    sc = excursion_forward._scenario_constants(scenario_params)
    profile = response_time.dash_control_profile(ac, sc, dash_speed=sc["speed_v_loiter"])
    result = excursion_forward.simulate_excursion(
        aircraft_params, scenario_params, control_profile=profile, aircraft_name="AeronaveTeste"
    )

    t_transit = response_time.transit_time_s(result, sc["radius_r"])
    assert 0.0 < t_transit < float(result["t"][-1])


def test_dash_profile_at_loiter_speed_is_level_flight_at_loiter_speed(fx_test_aircraft_and_scenario):
    """Com a velocidade de dash igual a de loiter, a ida reduz-se a voo
    nivelado a velocidade de loiter: a altura mantem-se na de loiter, a
    velocidade na vertical do alvo fica perto da de loiter, e t_transito
    fica perto de r a dividir pela velocidade de loiter."""
    aircraft_params, scenario_params = fx_test_aircraft_and_scenario

    ac = excursion_forward._aircraft_constants(aircraft_params, aircraft_name="AeronaveTeste")
    sc = excursion_forward._scenario_constants(scenario_params)

    profile = response_time.dash_control_profile(ac, sc, dash_speed=sc["speed_v_loiter"])
    result = excursion_forward.simulate_excursion(
        aircraft_params, scenario_params, control_profile=profile, aircraft_name="AeronaveTeste"
    )

    x = np.asarray(result["x"])
    h = np.asarray(result["h"])
    v = np.asarray(result["v"])
    r = sc["radius_r"]

    assert float(np.interp(r, x, h)) == pytest.approx(sc["altitude_h_loiter"], abs=20.0)
    assert float(np.interp(r, x, v)) == pytest.approx(sc["speed_v_loiter"], rel=0.1)

    t_transit = response_time.transit_time_s(result, r)
    assert t_transit == pytest.approx(r / sc["speed_v_loiter"], rel=0.15)


# ---------------------------------------------------------------------------
# O compromisso do Bloco D, com a margem de persistencia diaria real.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def atlantik_speed_sweep():
    aircraft_params = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    scenario_params = params.load_scenario_params(EXCURSAO_BASE_PATH)
    rows = response_time.response_time_speed_sweep(
        aircraft_params, scenario_params, aircraft_name="AtlantikSolar", num_points=4
    )
    return rows


def test_faster_dash_shortens_response_time(atlantik_speed_sweep):
    """O tempo de resposta nao pode subir quando a velocidade de dash sobe, e
    tem de descer estritamente entre a velocidade de loiter e a ponta do
    varrimento: dashar mais depressa e sempre pelo menos tao rapido."""
    rows = atlantik_speed_sweep
    dash_speeds = [r["dash_speed_m_s"] for r in rows]
    response_min = [r["response_time_min"] for r in rows]

    assert dash_speeds == sorted(dash_speeds)
    assert all(n <= p + 1e-6 for p, n in zip(response_min, response_min[1:]))
    assert response_min[-1] < response_min[0]


def test_faster_dash_does_not_increase_night_excursion_capacity(atlantik_speed_sweep):
    """A energia de uma excursao nao pode descer quando a velocidade de dash
    sobe, por isso a capacidade de excursoes noturnas, margem de
    persistencia a dividir por essa energia, nao pode subir: o preco de
    responder mais depressa e menos excursoes de noite."""
    rows = atlantik_speed_sweep
    excursion_energy = [r["excursion_energy_j"] for r in rows]
    night_capacity = [r["night_excursion_capacity"] for r in rows]

    assert all(n >= p - 1.0 for p, n in zip(excursion_energy, excursion_energy[1:]))
    assert all(n <= p for p, n in zip(night_capacity, night_capacity[1:]))
    # A margem de persistencia diaria e a mesma em todas as linhas, nao
    # depende da velocidade de dash.
    margins = {round(r["daily_persistence_margin_j"], 3) for r in rows}
    assert len(margins) == 1


def test_headline_response_time_in_plausible_band(atlantik_speed_sweep):
    """O numero de topo do AtlantikSolar no cenario excursao_base, raio de
    10 km: o tempo de resposta a velocidade de dash mais alta do
    varrimento fica na ordem de minutos a poucas dezenas de minutos, nem
    segundos nem horas."""
    fastest = atlantik_speed_sweep[-1]
    assert fastest["radius_r_m"] == pytest.approx(10000.0)
    assert 5.0 < fastest["response_time_min"] < 40.0
    assert fastest["transit_time_s"] > fastest["command_latency_s"]
    assert fastest["reached_target"]

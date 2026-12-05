"""Teste do estudo de dimensionamento da bateria, ver src/sim/battery_sizing.py.

Verifica as duas restricoes de viabilidade acrescentadas ao varrimento, a
massa maxima de descolagem, a que verdadeiramente morde, e a condicao de
lift off, aerodinamica, verificacao secundaria, ver a nota de cabecalho de
src/sim/battery_sizing.py: sem elas o varrimento encontrava um otimo de
cerca de 3960 W*h, uma bateria de 15.8 kg num aviao de 6.93 kg,
fisicamente impossivel.

Usa o AtlantikSolar real com o cenario loiter_verao, solsticio de verao, o
unico par ja validado no motor como capaz de loiter solar persistente de
vinte e quatro horas, ver a nota de cabecalho de
src/phases/phase2_loiter_solar.py e o README: sem uma aeronave que
consiga mesmo atravessar a noite nalgum tamanho de bateria do varrimento,
a capacidade de excursoes noturnas fica sempre nula e o otimo nao tem
como ser informativo.

O varrimento usado nos testes cobre de 0.15 a 1.5 vezes a capacidade
original, com resolucao fina, quinze pontos: a massa maxima de
descolagem do AtlantikSolar, 7.5 kg, ver config/aircraft/atlantiksolar.yaml,
limita a bateria fazivel a cerca de 876 W*h, bem dentro deste intervalo,
ao contrario do intervalo por omissao do modulo, 0.15 a 8 vezes, largo
demais para dar resolucao perto do limite estrutural.
"""
from pathlib import Path

import numpy as np
import pytest

from src.io import params
from src.sim import battery_sizing

ROOT = Path(__file__).resolve().parent.parent
ATLANTIKSOLAR_PATH = ROOT / "config" / "aircraft" / "atlantiksolar.yaml"
LEEUAV_PATH = ROOT / "config" / "aircraft" / "leeuav.yaml"
LOITER_VERAO_PATH = ROOT / "config" / "scenario" / "loiter_verao.yaml"

OLD_IMPOSSIBLE_OPTIMUM_WH = 3960.0


@pytest.fixture(scope="module")
def aircraft_params():
    return params.load_aircraft_params(ATLANTIKSOLAR_PATH)


@pytest.fixture(scope="module")
def sizing_rows(aircraft_params):
    scenario_params = params.load_scenario_params(LOITER_VERAO_PATH)

    original_capacity_wh, _ = params.require_value(aircraft_params, "battery.capacity_energy")
    capacities_wh = np.linspace(0.15 * original_capacity_wh, 1.5 * original_capacity_wh, 15)

    return battery_sizing.battery_sizing_sweep(
        aircraft_params, scenario_params, aircraft_name="AtlantikSolar", capacities_wh=capacities_wh
    )


# ---------------------------------------------------------------------------
# Campo novo do YAML, massa maxima de descolagem.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("aircraft_path", [ATLANTIKSOLAR_PATH, LEEUAV_PATH])
def test_max_takeoff_mass_field_present_and_above_design_mass(aircraft_path):
    """A massa maxima de descolagem tem de existir e ser maior do que a massa de
    projeto sem bateria extra, senao nem a bateria original caberia."""
    ac = params.load_aircraft_params(aircraft_path)
    max_takeoff_mass, units = params.require_value(ac, "mass.max_takeoff_mass")
    total_mass, _ = params.require_value(ac, "mass.total_mass")

    assert units == "kg"
    assert max_takeoff_mass > total_mass
    # Limite estrutural, muito menor do que uma bateria enorme permitiria,
    # nao um numero solto: fica a poucos quilos da massa de projeto.
    assert max_takeoff_mass < total_mass + 5.0


# ---------------------------------------------------------------------------
# Condicao de lift off, isolada da restricao de massa.
# ---------------------------------------------------------------------------


def test_liftoff_speed_grows_with_mass():
    """v_lof = sqrt(2 m g / (rho S C_Lmax)) tem de crescer com a massa: uma
    bateria maior pesa mais e exige mais velocidade para levantar."""
    v_lof_leve = battery_sizing._liftoff_speed_m_s(mass_kg=6.0, air_density=1.225, wing_area=1.735, cl_max=1.17)
    v_lof_pesado = battery_sizing._liftoff_speed_m_s(mass_kg=20.0, air_density=1.225, wing_area=1.735, cl_max=1.17)
    assert v_lof_pesado > v_lof_leve


def test_liftoff_condition_rejects_mass_whose_stall_speed_exceeds_v_max(aircraft_params):
    """Isola a condicao de lift off da restricao de massa: com uma massa maxima
    de descolagem folgada mas um v_max apertado, uma bateria grande o
    suficiente tem de ficar marcada infazivel por lift off, mesmo sem
    exceder a massa maxima de descolagem."""
    import copy

    scenario_params = params.load_scenario_params(LOITER_VERAO_PATH)

    ac = copy.deepcopy(aircraft_params)
    ac["mass"]["max_takeoff_mass"]["value"] = 1000.0  # folgada, nao morde
    ac["flight_envelope"]["v_max"]["value"] = 8.0  # apertado, perto do v_lof de projeto ~7.4 m/s

    rows = battery_sizing.battery_sizing_sweep(
        ac, scenario_params, aircraft_name="AtlantikSolar-teste-liftoff", capacities_wh=np.array([50.0, 1200.0])
    )

    leve, pesado = rows
    assert leve["mass_feasible"]
    assert leve["liftoff_feasible"]
    assert leve["feasible"]

    assert pesado["mass_feasible"]  # a massa maxima de descolagem nao morde aqui
    assert not pesado["liftoff_feasible"]  # mas o lift off recusa
    assert not pesado["feasible"]
    assert pesado["liftoff_speed_v_lof_m_s"] > pesado["v_max_m_s"]


# ---------------------------------------------------------------------------
# Restricao estrutural no varrimento e no otimo.
# ---------------------------------------------------------------------------


def test_sweep_never_marks_a_size_over_max_takeoff_mass_as_feasible(sizing_rows):
    for row in sizing_rows:
        if row["mass_feasible"]:
            assert row["total_mass_kg"] <= row["max_takeoff_mass_kg"]
        else:
            assert row["total_mass_kg"] > row["max_takeoff_mass_kg"]
            assert not row["feasible"]


def test_sweep_covers_nonviable_and_viable_batteries(sizing_rows):
    # A bateria mais pequena do varrimento nao deve atravessar a noite.
    assert sizing_rows[0]["night_excursion_capacity"] == 0
    assert not sizing_rows[0]["persistent"]

    # Nalgum ponto fazivel do varrimento a bateria deve ja atravessar a noite com folga.
    assert any(row["persistent"] and row["night_excursion_capacity"] > 0 for row in sizing_rows)


def test_total_mass_increases_monotonically_with_capacity(sizing_rows):
    masses = [row["total_mass_kg"] for row in sizing_rows]
    assert all(b > a for a, b in zip(masses, masses[1:]))


def test_find_optimal_capacity_never_exceeds_max_takeoff_mass(sizing_rows):
    optimal = battery_sizing.find_optimal_capacity(sizing_rows)
    assert optimal["total_mass_kg"] <= optimal["max_takeoff_mass_kg"]
    assert optimal["feasible"]


def test_optimal_capacity_is_near_real_battery_not_the_old_impossible_optimum(sizing_rows):
    """Criterio de saida da correcao: o otimo constrangido cai perto da bateria
    real, 720 W*h, e fica muito longe do otimo de cerca de 3960 W*h que a varredura
    sem restricao de massa encontrava, uma bateria fisicamente impossivel
    para este airframe."""
    optimal = battery_sizing.find_optimal_capacity(sizing_rows)

    original_capacity_wh, _ = params.require_value(
        params.load_aircraft_params(ATLANTIKSOLAR_PATH), "battery.capacity_energy"
    )

    assert optimal["capacity_wh"] < OLD_IMPOSSIBLE_OPTIMUM_WH / 2.0
    assert optimal["capacity_wh"] == pytest.approx(original_capacity_wh, rel=0.5)
    assert optimal["night_excursion_capacity"] > 0

    # E de facto o maximo da metrica reportada entre os tamanhos faziveis.
    feasible_rows = [row for row in sizing_rows if row["feasible"]]
    assert optimal["night_excursion_capacity"] == max(row["night_excursion_capacity"] for row in feasible_rows)


def test_corner_optimum_sits_at_the_max_takeoff_mass_boundary(sizing_rows):
    """Se o otimo constrangido for de canto, tem de ser mesmo a maior capacidade
    fazivel do varrimento, encostada ao limite de massa maxima de
    descolagem, a leitura de que o AtlantikSolar ja usa toda a bateria que
    o airframe permite."""
    optimal = battery_sizing.find_optimal_capacity(sizing_rows)
    feasible_capacities = [row["capacity_wh"] for row in sizing_rows if row["feasible"]]

    if optimal["is_corner_optimum"]:
        assert optimal["capacity_wh"] == max(feasible_capacities)
        assert optimal["total_mass_kg"] == pytest.approx(optimal["max_takeoff_mass_kg"], rel=0.05)


def test_find_optimal_capacity_raises_when_nothing_is_feasible():
    infeasible_rows = [
        {"capacity_wh": 100.0, "total_mass_kg": 50.0, "max_takeoff_mass_kg": 7.5, "feasible": False,
         "night_excursion_capacity": 0},
        {"capacity_wh": 200.0, "total_mass_kg": 60.0, "max_takeoff_mass_kg": 7.5, "feasible": False,
         "night_excursion_capacity": 0},
    ]
    with pytest.raises(ValueError):
        battery_sizing.find_optimal_capacity(infeasible_rows)


def test_persistence_margin_covers_morning_deficit():
    """A margem tem de apanhar o defice depois do nascer do sol, ate a recolha igualar o consumo."""
    from src.sim import guidance_policy as g
    from src.physics import solar

    ac_p = params.load_aircraft_params(ROOT / "config" / "aircraft" / "atlantiksolar.yaml")
    sc_p = params.load_scenario_params(ROOT / "config" / "scenario" / "excursao_base.yaml")
    ac, sc = g._aircraft_constants(ac_p), g._scenario_constants(sc_p)
    p_sol = g._solar_power_fn(ac, sc, solar.effective_harvest_efficiency(ac_p), 1.0)
    ref = g._integrate(ac, sc, p_sol, lambda t, E: {"v": sc["speed_v_loiter"]}, 12.0, 24.0, 30.0)
    margin = battery_sizing._daily_persistence_margin_j(ac_p, sc_p)
    assert margin == pytest.approx(ref["min_energy_margin_j"], rel=0.03)

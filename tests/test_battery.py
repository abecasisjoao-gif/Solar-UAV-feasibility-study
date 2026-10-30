"""Testes do acoplamento massa-energia da bateria, ver src/physics/battery.py.

Confirma que a massa total sobe corretamente quando a energia da
bateria sobe, o requisito central do acoplamento: sem ele,
aumentar a bateria daria energia de graca.
"""
from pathlib import Path

import pytest

from src.io import params
from src.physics import battery

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"


@pytest.fixture(scope="module")
def aircraft_params():
    return params.load_aircraft_params(AIRCRAFT_TEST_PATH)


def test_battery_mass_from_energy_matches_density():
    # 720 Wh a 200 Wh/kg devem dar 3.6 kg.
    mass_kg = battery.battery_mass_from_energy(720.0 * 3600.0, 200.0)
    assert mass_kg == pytest.approx(3.6, rel=1e-9)


def test_total_mass_recovers_original_at_current_capacity(aircraft_params):
    """Recalcular a massa total com a capacidade de bateria ja existente no YAML
    tem de reproduzir, pelo menos aproximadamente, a massa total ja existente,
    ja que a massa de bateria atual e a densidade sao consistentes por construcao."""
    current_capacity_j, _ = params.require_value(aircraft_params, "battery.initial_energy_e0")
    total_mass, _ = params.require_value(aircraft_params, "mass.total_mass")

    recalculated = battery.total_mass_with_battery(aircraft_params, current_capacity_j, aircraft_name="AeronaveTeste")
    assert recalculated == pytest.approx(total_mass, rel=0.2)


def test_total_mass_increases_with_battery_energy(aircraft_params):
    small_capacity_j = 200.0 * 3600.0
    large_capacity_j = 2000.0 * 3600.0

    mass_small = battery.total_mass_with_battery(aircraft_params, small_capacity_j, aircraft_name="AeronaveTeste")
    mass_large = battery.total_mass_with_battery(aircraft_params, large_capacity_j, aircraft_name="AeronaveTeste")

    assert mass_large > mass_small

    # A diferenca de massa tem de bater exatamente com a diferenca de energia a
    # dividir pela densidade energetica, o acoplamento e linear por construcao.
    energy_density, _ = params.require_value(aircraft_params, "battery.energy_density_wh_per_kg")
    expected_diff_kg = (large_capacity_j - small_capacity_j) / 3600.0 / energy_density
    assert (mass_large - mass_small) == pytest.approx(expected_diff_kg, rel=1e-9)


def test_total_mass_without_battery_is_positive(aircraft_params):
    """A massa sem bateria, massa total menos massa de bateria atual, tem de ser positiva,
    senao o acoplamento produziria massas totais fisicamente absurdas para baterias pequenas."""
    total_mass, _ = params.require_value(aircraft_params, "mass.total_mass")
    battery_mass, _ = params.require_value(aircraft_params, "mass.battery_mass")
    assert total_mass - battery_mass > 0.0

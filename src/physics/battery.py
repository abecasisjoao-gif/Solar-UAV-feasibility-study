"""Acoplamento massa-energia da bateria.

Aumentar a energia da bateria aumenta a sua massa, fisicamente: a massa
da bateria e a energia a dividir pela densidade energetica,
battery.energy_density_wh_per_kg no YAML de aeronave, marcada com a
fonte, ver config/aircraft/atlantiksolar.yaml e
config/aircraft/leeuav.yaml.

massa_bateria = energia / densidade_energetica

A massa total da aeronave e a massa sem bateria, a massa total atual
menos a massa de bateria atual, ambas do YAML, mais a massa da nova
bateria:

massa_total_nova = (massa_total - massa_bateria) + massa_bateria_nova

Sem este acoplamento, aumentar o tamanho da bateria seria energia de
graca, fisicamente falso: a aerodinamica e o consumo, que dependem da
massa atraves do coeficiente de sustentacao de equilibrio e do arrasto
induzido, ver src/physics/aero.py, nao mudariam com o tamanho da
bateria, e nao existiria nenhum otimo de dimensionamento, ver
src/sim/battery_sizing.py, o modulo que usa este acoplamento para
varrer o tamanho da bateria.
"""
from __future__ import annotations

from src.io import params

JOULES_PER_WATT_HOUR = 3600.0


def battery_mass_from_energy(energy_capacity_j: float, energy_density_wh_per_kg: float) -> float:
    """Massa da bateria, em kg, dada a sua capacidade de energia, em J, e a densidade energetica, em Wh/kg."""
    capacity_wh = energy_capacity_j / JOULES_PER_WATT_HOUR
    return capacity_wh / energy_density_wh_per_kg


def total_mass_with_battery(aircraft_params: dict, new_battery_capacity_j: float, aircraft_name: str = "") -> float:
    """Massa total da aeronave, em kg, recalculada para uma nova capacidade de bateria.

    Le a massa total e a massa de bateria atuais, e a densidade
    energetica, do YAML de aeronave, e devolve a massa total sem
    bateria mais a massa da bateria de tamanho novo, ver a nota de
    cabecalho do modulo.
    """

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    total_mass = rv("mass.total_mass")
    current_battery_mass = rv("mass.battery_mass")
    energy_density = rv("battery.energy_density_wh_per_kg")

    mass_without_battery = total_mass - current_battery_mass
    new_battery_mass = battery_mass_from_energy(new_battery_capacity_j, energy_density)
    return mass_without_battery + new_battery_mass

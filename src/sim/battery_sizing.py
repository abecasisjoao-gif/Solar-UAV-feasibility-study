"""Estudo de dimensionamento da bateria.

Com o acoplamento massa-energia de src/physics/battery.py, varre o
tamanho da bateria, de pequena a grande, e para cada tamanho calcula,
reutilizando o modelo de energia ja existente no motor, tres grandezas:

- a energia de uma excursao, por integracao para a frente com o perfil
  de controlo simples por omissao, ver src/sim/excursion_forward.py;
- a margem de persistencia no loiter diario, o minimo da energia da
  bateria ao longo de vinte e quatro horas de loiter solar, a partir da
  descolagem ao amanhecer, menos a reserva minima, reutilizando a
  simulacao de balanco de energia da Fase zero,
  src/phases/phase0_reproduce.py;
- a capacidade de excursoes noturnas, quantas excursoes a margem de
  persistencia acima cobre, floor da margem a dividir pela energia de
  uma excursao, zero se a margem for negativa, a aeronave nem sequer
  atravessa a noite.

Sem mais nada, este compromisso sozinho nao chega: o acoplamento
massa-energia deixa a massa crescer sem limite, e o otimo encontrado
pode ser fisicamente impossivel, uma bateria maior do que o airframe
alguma vez poderia levantar. Por isso o varrimento aplica duas
restricoes de viabilidade a cada tamanho de bateria, ver
_liftoff_speed_m_s e battery_sizing_sweep:

- restricao estrutural, a que de facto limita: a massa total,
  aeronave mais bateria, nao pode exceder mass.max_takeoff_mass do YAML
  de aeronave, o limite que o airframe suporta, muito menor do que a
  aerodinamica sozinha permitiria;
- condicao de lift off, aerodinamica, verificacao secundaria: a
  velocidade de descolagem, v_lof = sqrt(2 m g / (rho S C_Lmax)), que
  cresce com a massa, tem de ficar dentro do envelope de voo, v_lof
  menor ou igual a v_max, senao a aeronave nao gera sustentacao
  suficiente a nenhuma velocidade admissivel. Esta condicao sozinha e
  permissiva, deixa passar massas ainda grandes se a velocidade maxima
  do envelope for alta. Quem limita na pratica e a restricao estrutural
  acima, mas o varrimento verifica as duas.

Um tamanho de bateria que viole qualquer uma das duas fica marcado
infazivel e fora da procura do otimo, ver find_optimal_capacity. O
otimo existe porque uma bateria pequena de mais nao atravessa a noite,
margem negativa, capacidade de excursoes noturnas nula, e uma bateria
grande de mais pesa mais, o que sobe o consumo de voo, ver
src/physics/aero.py, e reduz a margem de persistencia, que depende so
do balanco solar menos o consumo, nao da capacidade em si: a energia
solar captada nao muda com a massa, mas o consumo sim. A capacidade de
excursoes noturnas cresce a partir de zero assim que a bateria atinge
o tamanho minimo viavel, e decresce a partir dai, a medida que o peso
extra come a margem mais depressa do que a capacidade adicional
compensa. Sem a restricao de massa, esse decrescimo so aparece bem
depois do que o airframe aguenta, ver a nota de cabecalho do resultado
em find_optimal_capacity: dentro do intervalo fazivel o otimo pode
ficar encostado ao limite de massa maxima de descolagem, um otimo de
canto, nao interior. Quando acontece, a aeronave ja usa toda a bateria
que o airframe permite.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from src.io import params
from src.physics import battery
from src.sim import excursion_forward

JOULES_PER_WATT_HOUR = 3600.0
GRAVITY = 9.80665


def _liftoff_speed_m_s(mass_kg: float, air_density: float, wing_area: float, cl_max: float) -> float:
    """Velocidade de descolagem, ou de perda, v_lof = sqrt(2 m g / (rho S C_Lmax)).

    A velocidade minima a que a aeronave gera sustentacao igual ao peso,
    ver a nota de cabecalho do modulo. Cresce com a massa: uma bateria
    maior pesa mais e exige mais velocidade para levantar.
    """
    return math.sqrt(2.0 * mass_kg * GRAVITY / (air_density * wing_area * cl_max))


def _aircraft_params_with_capacity(aircraft_params: dict, capacity_wh: float, aircraft_name: str = "") -> dict:
    """Devolve uma copia dos parametros de aeronave com a bateria redimensionada.

    Recalcula, a partir da nova capacidade, a energia inicial, plena
    carga, a reserva minima, na mesma fracao da capacidade que a
    aeronave original, a massa da bateria e a massa total, pelo
    acoplamento massa-energia de src/physics/battery.py. Todos os
    restantes campos, geometria, aerodinamica, propulsao, mantem-se
    inalterados.
    """

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    original_capacity_wh = rv("battery.capacity_energy")
    original_reserve_j = rv("battery.reserve_energy_e_res")
    reserve_fraction = original_reserve_j / (original_capacity_wh * JOULES_PER_WATT_HOUR)
    energy_density = rv("battery.energy_density_wh_per_kg")

    capacity_j = capacity_wh * JOULES_PER_WATT_HOUR
    new_total_mass = battery.total_mass_with_battery(aircraft_params, capacity_j, aircraft_name=aircraft_name)
    new_battery_mass = battery.battery_mass_from_energy(capacity_j, energy_density)

    variant = copy.deepcopy(aircraft_params)
    variant["battery"]["capacity_energy"]["value"] = capacity_wh
    variant["battery"]["initial_energy_e0"]["value"] = capacity_j
    variant["battery"]["reserve_energy_e_res"]["value"] = reserve_fraction * capacity_j
    variant["mass"]["battery_mass"]["value"] = new_battery_mass
    variant["mass"]["total_mass"]["value"] = new_total_mass
    return variant


def _daily_persistence_margin_j(aircraft_params: dict, scenario_params: dict, aircraft_name: str = "") -> float:
    """Margem de persistencia no loiter diario: minimo da energia da bateria ao longo de
    vinte e quatro horas, a partir da descolagem ao amanhecer, menos a reserva minima.

    Reutiliza a simulacao de balanco de energia ja existente da Fase
    zero, src/phases/phase0_reproduce.py, com painel horizontal e ceu
    limpo, sem procurar o melhor instante de descolagem: a descolagem
    ao amanhecer e a escolha operacional ja documentada nessa fase, ver
    a nota de cabecalho de phase0_reproduce.py, e evita repetir a busca
    de vinte e quatro instantes candidatos a cada tamanho de bateria
    deste varrimento.
    """
    from src.phases import phase0_reproduce
    from src.physics import solar

    sc = phase0_reproduce._scenario_constants(scenario_params)
    day_of_year = solar.day_of_year_from_date(sc["date"])
    t_sunrise = solar.sunrise_time_hours(day_of_year, np.radians(sc["latitude"]))

    _, E, _, _, _ = phase0_reproduce._simulate_from_launch_time(
        aircraft_params, scenario_params, t_sunrise, aircraft_name=aircraft_name
    )

    reserve_j, _ = params.require_value(aircraft_params, "battery.reserve_energy_e_res", aircraft_name=aircraft_name)
    return float(np.min(E) - reserve_j)


def battery_sizing_sweep(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    capacities_wh: np.ndarray | None = None,
) -> list[dict]:
    """Varre o tamanho da bateria e calcula, para cada tamanho, o compromisso massa-energia.

    Por omissao, varre de 0.15 a 8 vezes a capacidade da bateria
    original do YAML de aeronave, doze pontos. O intervalo e largo de
    proposito: cobre tanto baterias pequenas de mais, que nao
    atravessam a noite, como baterias muito grandes, em que o CL de
    equilibrio de voo nivelado, que cresce com a massa, ver
    src/ode/loiter_ode.py, sobe o arrasto induzido de forma
    aproximadamente quadratica, ate o consumo extra superar o que a
    energia solar do dia consegue cobrir, ver a nota de cabecalho do
    modulo. Para o AtlantikSolar, o otimo cai tipicamente a poucas
    vezes a capacidade original, bem dentro deste intervalo, nao numa
    das pontas.
    """
    if capacities_wh is None:
        original_capacity_wh, _ = params.require_value(
            aircraft_params, "battery.capacity_energy", aircraft_name=aircraft_name
        )
        capacities_wh = np.linspace(0.15 * original_capacity_wh, 8.0 * original_capacity_wh, 12)

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    max_takeoff_mass_kg = rv("mass.max_takeoff_mass")
    air_density = rv("aerodynamics.air_density_reference")
    wing_area = rv("geometry.wing_area")
    cl_max = rv("aerodynamics.cl_max")
    v_max = rv("flight_envelope.v_max")

    rows = []
    for capacity_wh in capacities_wh:
        capacity_wh = float(capacity_wh)
        variant = _aircraft_params_with_capacity(aircraft_params, capacity_wh, aircraft_name=aircraft_name)

        total_mass, _ = params.require_value(variant, "mass.total_mass", aircraft_name=aircraft_name)
        battery_mass, _ = params.require_value(variant, "mass.battery_mass", aircraft_name=aircraft_name)
        reserve_j, _ = params.require_value(variant, "battery.reserve_energy_e_res", aircraft_name=aircraft_name)

        mass_feasible = total_mass <= max_takeoff_mass_kg
        liftoff_speed_v_lof = _liftoff_speed_m_s(total_mass, air_density, wing_area, cl_max)
        liftoff_feasible = liftoff_speed_v_lof <= v_max
        feasible = mass_feasible and liftoff_feasible

        if feasible:
            excursion_result = excursion_forward.simulate_excursion(
                variant, scenario_params, aircraft_name=aircraft_name
            )
            excursion_energy_j = float(excursion_result["E"][0] - excursion_result["E"][-1])
            margin_j = _daily_persistence_margin_j(variant, scenario_params, aircraft_name=aircraft_name)
            night_excursion_capacity = (
                int(math.floor(margin_j / excursion_energy_j)) if margin_j > 0.0 and excursion_energy_j > 0.0 else 0
            )
        else:
            # Bateria infazivel, nem sequer aeronave capaz de descolar ou dentro
            # da massa maxima de descolagem, nao vale a pena simular a excursao
            # nem o loiter diario para um tamanho que ja esta fora de causa.
            excursion_energy_j = float("nan")
            margin_j = float("nan")
            night_excursion_capacity = 0

        rows.append(
            {
                "capacity_wh": capacity_wh,
                "total_mass_kg": float(total_mass),
                "battery_mass_kg": float(battery_mass),
                "reserve_energy_j": float(reserve_j),
                "excursion_energy_j": excursion_energy_j,
                "daily_persistence_margin_j": margin_j,
                "night_excursion_capacity": night_excursion_capacity,
                "persistent": bool(feasible and margin_j >= 0.0),
                "max_takeoff_mass_kg": float(max_takeoff_mass_kg),
                "mass_feasible": mass_feasible,
                "liftoff_speed_v_lof_m_s": float(liftoff_speed_v_lof),
                "v_max_m_s": float(v_max),
                "liftoff_feasible": liftoff_feasible,
                "feasible": feasible,
            }
        )
    return rows


def find_optimal_capacity(rows: list[dict]) -> dict:
    """Escolhe a capacidade otima entre os tamanhos de bateria fazíveis do varrimento.

    Fazivel significa que passa as duas restricoes de viabilidade de
    battery_sizing_sweep, a massa maxima de descolagem e a condicao de
    lift off, ver a nota de cabecalho do modulo. Entre os fazíveis,
    escolhe a maior capacidade de excursoes noturnas, desempate pela
    menor capacidade de bateria entre empates.

    O dicionario devolvido tem um campo extra, is_corner_optimum,
    verdadeiro quando o otimo cai exatamente na maior capacidade fazivel
    do varrimento e existe pelo menos um tamanho maior no varrimento que
    e infazivel: um otimo de canto, encostado ao limite de viabilidade,
    nao um otimo interior. Nesse caso a aeronave ja usa toda a bateria que
    o airframe permite, e o limite vem da massa, nao do compromisso
    energia-massa.
    """
    feasible_rows = [r for r in rows if r["feasible"]]
    if not feasible_rows:
        raise ValueError(
            "Nenhum tamanho de bateria do varrimento e fazivel: todos excedem a massa "
            "maxima de descolagem ou falham a condicao de lift off. Alargar o varrimento "
            "para baixo ou rever mass.max_takeoff_mass no YAML de aeronave."
        )

    optimal = dict(max(feasible_rows, key=lambda r: (r["night_excursion_capacity"], -r["capacity_wh"])))

    max_feasible_capacity = max(r["capacity_wh"] for r in feasible_rows)
    constraint_active = any(
        (not r["feasible"]) and r["capacity_wh"] > max_feasible_capacity for r in rows
    )
    optimal["is_corner_optimum"] = optimal["capacity_wh"] == max_feasible_capacity and constraint_active
    return optimal


def _write_outputs(rows: list[dict], optimal: dict, run_dir: Path, aircraft_name: str) -> None:
    """Escreve a tabela do varrimento, o grafico do compromisso, e o resumo com o otimo assinalado."""
    import csv
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = list(rows[0].keys())
    with open(run_dir / "varrimento_bateria.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    capacities = [r["capacity_wh"] for r in rows]
    night_capacity = [r["night_excursion_capacity"] for r in rows]
    margin_j = [r["daily_persistence_margin_j"] for r in rows]
    total_mass = [r["total_mass_kg"] for r in rows]
    feasible_mask = [r["feasible"] for r in rows]
    max_takeoff_mass_kg = rows[0]["max_takeoff_mass_kg"]

    fig, (ax_main, ax_trade) = plt.subplots(2, 1, figsize=(9, 8))

    feasible_capacities = [c for c, f in zip(capacities, feasible_mask) if f]
    feasible_night_capacity = [n for n, f in zip(night_capacity, feasible_mask) if f]
    infeasible_capacities = [c for c, f in zip(capacities, feasible_mask) if not f]

    ax_main.plot(feasible_capacities, feasible_night_capacity, marker="o", color="tab:blue", label="Fazivel")
    if infeasible_capacities:
        ax_main.scatter(
            infeasible_capacities,
            [0] * len(infeasible_capacities),
            marker="x",
            color="tab:gray",
            label="Infazivel, massa ou lift off",
            zorder=4,
        )
    ax_main.axvline(optimal["capacity_wh"], color="tab:red", linestyle="--", label="Tamanho otimo constrangido")
    ax_main.scatter([optimal["capacity_wh"]], [optimal["night_excursion_capacity"]], color="tab:red", zorder=5)
    ax_main.set_xlabel("Capacidade da bateria [W*h]")
    ax_main.set_ylabel("Capacidade de excursoes noturnas [numero]")
    titulo_otimo = "otimo de canto" if optimal["is_corner_optimum"] else "otimo interior"
    ax_main.set_title(f"Compromisso de dimensionamento da bateria, {aircraft_name} ({titulo_otimo})")
    ax_main.legend()
    ax_main.grid(True)

    ax_margin = ax_trade
    ax_margin.plot(capacities, margin_j, color="tab:green", label="Margem de persistencia diaria [J]")
    ax_margin.axhline(0.0, color="gray", linestyle=":")
    ax_margin.set_xlabel("Capacidade da bateria [W*h]")
    ax_margin.set_ylabel("Margem de persistencia [J]", color="tab:green")
    ax_margin.tick_params(axis="y", labelcolor="tab:green")
    ax_margin.grid(True)

    ax_mass = ax_margin.twinx()
    ax_mass.plot(capacities, total_mass, color="tab:orange", label="Massa total [kg]")
    ax_mass.axhline(max_takeoff_mass_kg, color="tab:red", linestyle=":", label="Massa maxima de descolagem [kg]")
    ax_mass.set_ylabel("Massa total [kg]", color="tab:orange")
    ax_mass.tick_params(axis="y", labelcolor="tab:orange")
    ax_mass.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(run_dir / "dimensionamento_bateria.png", dpi=150)
    plt.close(fig)

    summary = {
        "aircraft": aircraft_name,
        "optimal_capacity_wh": optimal["capacity_wh"],
        "optimal_night_excursion_capacity": optimal["night_excursion_capacity"],
        "optimal_total_mass_kg": optimal["total_mass_kg"],
        "optimal_daily_persistence_margin_j": optimal["daily_persistence_margin_j"],
        "max_takeoff_mass_kg": max_takeoff_mass_kg,
        "optimal_is_corner_solution": optimal["is_corner_optimum"],
        "swept_capacities_wh": capacities,
        "note": (
            "O otimo existe porque uma bateria pequena de mais nao atravessa a noite, margem de "
            "persistencia negativa, capacidade de excursoes noturnas nula, e uma bateria grande de "
            "mais pesa mais, o que sobe o consumo de voo e reduz a margem de persistencia. So se "
            "procura entre tamanhos fazíveis, que respeitam a massa maxima de descolagem e a "
            "condicao de lift off, ver a nota de cabecalho de src/sim/battery_sizing.py. "
            + (
                "Este otimo e de canto, encostado ao limite de massa maxima de descolagem: a "
                "aeronave ja usa toda a bateria que o airframe permite, esta dimensionada no "
                "limite estrutural, nao no limite do compromisso energia-massa em si."
                if optimal["is_corner_optimum"]
                else "Este otimo e interior, nem na bateria minima nem no limite de massa maxima de "
                "descolagem do varrimento, a assinatura de um compromisso genuino entre atravessar "
                "a noite e nao deixar o peso extra comer a margem de persistencia."
            )
        ),
        "rows": rows,
    }
    with open(run_dir / "resumo_dimensionamento.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(
        f"Tamanho otimo constrangido: {optimal['capacity_wh']:.1f} W*h, "
        f"{optimal['night_excursion_capacity']} excursoes noturnas, "
        f"massa total {optimal['total_mass_kg']:.2f} kg de {max_takeoff_mass_kg:.2f} kg maximos, "
        f"margem de persistencia {optimal['daily_persistence_margin_j']:.1f} J"
    )
    if optimal["is_corner_optimum"]:
        print(
            "Otimo DE CANTO: encostado ao limite de massa maxima de descolagem. "
            "A aeronave ja usa toda a bateria que o airframe permite."
        )
    else:
        print("Otimo INTERIOR: nem na bateria minima nem no limite de massa maxima de descolagem do varrimento.")


def main(argv=None) -> Path:
    """Ponto de entrada de linha de comando: corre o estudo de dimensionamento e guarda os resultados.

    Exemplo, a partir da raiz do repositorio:

        python -m src.sim.battery_sizing --aircraft atlantiksolar --scenario excursao_base
    """
    import argparse

    from src.run import RESULTS_DIR, _aircraft_path, _scenario_path

    parser = argparse.ArgumentParser(description="Estudo de dimensionamento da bateria")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument("--num-points", type=int, default=12, help="numero de tamanhos de bateria no varrimento")
    parser.add_argument("--min-factor", type=float, default=0.15, help="menor tamanho, fracao da capacidade original")
    parser.add_argument("--max-factor", type=float, default=8.0, help="maior tamanho, fracao da capacidade original")
    args = parser.parse_args(argv)

    aircraft_path = _aircraft_path(args.aircraft)
    scenario_path = _scenario_path(args.scenario)
    aircraft_params = params.load_aircraft_params(aircraft_path)
    scenario_params = params.load_scenario_params(scenario_path)
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    original_capacity_wh, _ = params.require_value(aircraft_params, "battery.capacity_energy", aircraft_name=aircraft_name)
    capacities_wh = np.linspace(
        args.min_factor * original_capacity_wh, args.max_factor * original_capacity_wh, args.num_points
    )

    rows = battery_sizing_sweep(aircraft_params, scenario_params, aircraft_name=aircraft_name, capacities_wh=capacities_wh)
    optimal = find_optimal_capacity(rows)

    aircraft_tag = Path(args.aircraft).stem
    scenario_tag = Path(args.scenario).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_dimensionamento_bateria"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(rows, optimal, run_dir, aircraft_name)
    return run_dir


if __name__ == "__main__":
    main()

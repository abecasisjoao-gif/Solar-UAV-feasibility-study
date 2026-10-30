"""Ponto de entrada do motor de simulacao de trajetoria.

Recebe por linha de comando a aeronave, o cenario e a fase, carrega os
ficheiros YAML correspondentes, valida-os, monta o problema de otimizacao da
fase escolhida, corre-o com o driver configurado e escreve os resultados na
pasta results/. Nenhum valor de aeronave entra diretamente no codigo, tudo
vem dos ficheiros de configuracao.

A escolha do driver de otimizacao e um unico ponto de configuracao, a funcao
build_driver abaixo, e nao toca na modelacao das fases.

Exemplos de uso, a partir da raiz do repositorio:

    python -m src.run --aircraft atlantiksolar --scenario excursao_base --phase 1
    python -m src.run --aircraft leeuav --scenario excursao_base --phase 1 --driver pyoptsparse
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openmdao.api as om

from src.io import params

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_DIR = ROOT / "config" / "aircraft"
SCENARIO_DIR = ROOT / "config" / "scenario"
RISK_DIR = ROOT / "config" / "risco"
RESULTS_DIR = ROOT / "results"

LEEUAV_PATH = AIRCRAFT_DIR / "leeuav.yaml"
ATLANTIKSOLAR_PATH = AIRCRAFT_DIR / "atlantiksolar.yaml"

# Indice de ceu limpo climatologico ilustrativo. A Fase dois usa-o so para
# reportar o numero defensavel ao lado do limite otimista de ceu limpo, kc
# igual a um, ver a nota de cabecalho no resumo da Fase dois. Nao vem do
# cenario porque representa um cenario meteorologico alternativo e nao o
# escolhido pelo utilizador.
REALISTIC_CLEARNESS_INDEX = 0.6

# Elevacoes solares ilustrativas que a Fase tres usa para reportar o ganho do
# pranchamento em duas posicoes do sol: sol baixo, tipico de manha ou fim de
# tarde, e sol alto, meio-dia de verao. Ver a nota de cabecalho de
# src/phases/phase3_loiter_3d.py. Nao vem do cenario, e uma escolha do
# relatorio.
LOW_SUN_ELEVATION_DEG = 20.0
HIGH_SUN_ELEVATION_DEG = 60.0


def build_driver(driver_name: str, optimizer: str | None = None) -> om.Driver:
    """Ponto unico de configuracao do driver de otimizacao.

    Por omissao devolve o ScipyOptimizeDriver com SLSQP, sem dependencias
    pesadas. Se driver_name for pyoptsparse, devolve o pyOptSparseDriver com
    IPOPT, que tem de estar instalado a parte, ver o README. Trocar de driver
    nao exige mexer nos ficheiros de src/phases ou src/ode, so nesta funcao ou
    nos argumentos de linha de comando.
    """
    if driver_name == "scipy":
        driver = om.ScipyOptimizeDriver(optimizer=optimizer or "SLSQP")
        driver.options["maxiter"] = 300
        driver.options["tol"] = 1e-6
        return driver
    if driver_name == "pyoptsparse":
        driver = om.pyOptSparseDriver(optimizer=optimizer or "IPOPT")
        if driver.options["optimizer"] == "IPOPT":
            driver.opt_settings["max_iter"] = 300
            driver.opt_settings["print_level"] = 3
        return driver
    raise ValueError(f"Driver desconhecido: {driver_name}, use scipy ou pyoptsparse")


def _aircraft_path(aircraft: str) -> Path:
    known = {"leeuav": LEEUAV_PATH, "atlantiksolar": ATLANTIKSOLAR_PATH}
    if aircraft in known:
        return known[aircraft]
    candidate = Path(aircraft)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Aeronave '{aircraft}' desconhecida, use leeuav, atlantiksolar, ou o caminho para um ficheiro YAML"
    )


def _scenario_path(scenario: str) -> Path:
    candidate = SCENARIO_DIR / f"{scenario}.yaml"
    if candidate.exists():
        return candidate
    candidate = Path(scenario)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Cenario '{scenario}' nao encontrado em {SCENARIO_DIR} nem como caminho direto")


def _risk_path(risk: str) -> Path:
    """Resolve o nome de um ficheiro de risco em config/risco, ou um caminho direto.

    Usado pelo estudo de cobertura nacional do Bloco C, ver
    src/sim/coverage.py.
    """
    candidate = RISK_DIR / f"{risk}.yaml"
    if candidate.exists():
        return candidate
    candidate = Path(risk)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Ficheiro de risco '{risk}' nao encontrado em {RISK_DIR} nem como caminho direto")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Motor de simulacao de trajetoria de UAV solar")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument("--phase", required=True, choices=["0", "1", "2", "3"], help="fase da escada de fidelidade")
    parser.add_argument(
        "--driver",
        default=None,
        choices=["scipy", "pyoptsparse"],
        help=(
            "driver de otimizacao, por omissao scipy exceto na Fase tres, que usa pyoptsparse, "
            "IPOPT, por omissao, ver a nota de driver trocavel de src/phases/phase3_loiter_3d.py"
        ),
    )
    parser.add_argument("--optimizer", default=None, help="nome do otimizador dentro do driver escolhido")
    parser.add_argument("--num-segments", type=int, default=10, help="numero de segmentos de colocacao, tem de ser par")
    parser.add_argument("--transcription-order", type=int, default=3, help="ordem da transcricao Radau")
    parser.add_argument("--skip-pair-validation", action="store_true", help="nao validar a consistencia estrutural entre leeuav.yaml e atlantiksolar.yaml")
    return parser.parse_args(argv)


def run(argv=None) -> Path:
    args = parse_args(argv)

    # Driver por omissao: scipy, SLSQP, em todas as fases exceto a Fase tres,
    # que usa pyoptsparse, IPOPT. A Fase tres e mais nao linear e tem mais
    # liberdade que as outras (orbita de forma livre confinada a zona de
    # vigilancia, ver a nota de cabecalho de src/phases/phase3_loiter_3d.py), e
    # o SLSQP nao chega. Continua trocavel por --driver.
    if args.driver is None:
        args.driver = "pyoptsparse" if args.phase == "3" else "scipy"

    if not args.skip_pair_validation:
        params.validate_aircraft_pair(LEEUAV_PATH, ATLANTIKSOLAR_PATH)

    aircraft_path = _aircraft_path(args.aircraft)
    scenario_path = _scenario_path(args.scenario)
    aircraft_params = params.load_aircraft_params(aircraft_path)
    scenario_params = params.load_scenario_params(scenario_path)
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    if args.phase == "0":
        from src.phases import phase0_reproduce

        report = phase0_reproduce.simulate_and_report(aircraft_params, scenario_params, aircraft_name=aircraft_name)

        run_dir = _make_run_dir(args.aircraft, args.scenario, args.phase)
        _write_phase0_outputs(report, run_dir, aircraft_name, aircraft_params)
        return run_dir

    if args.phase == "1":
        from src.phases import phase1_excursion

        prob, phase = phase1_excursion.build_phase1_problem(
            aircraft_params,
            scenario_params,
            aircraft_name=aircraft_name,
            num_segments=args.num_segments,
            transcription_order=args.transcription_order,
        )
        prob.driver = build_driver(args.driver, args.optimizer)
        prob.setup()
        phase1_excursion.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name=aircraft_name)

        result = prob.run_driver()
        if not result.success:
            print(f"Aviso: o otimizador nao convergiu, motivo: {result.exit_status}", file=sys.stderr)

        run_dir = _make_run_dir(args.aircraft, args.scenario, args.phase)
        _write_phase1_outputs(prob, run_dir, aircraft_name, args)
        return run_dir

    if args.phase == "2":
        from src.phases import phase2_loiter_solar

        # Corre-se a fase duas vezes: uma em ceu limpo, kc igual a um, o limite
        # otimista, e outra com um kc real climatologico ilustrativo, o numero
        # defensavel. Ver a nota de cabecalho no resumo escrito abaixo e a nota
        # equivalente no topo de phase2_loiter_solar.py.
        clear_result = _run_phase2_optimization(
            phase2_loiter_solar, aircraft_params, scenario_params, aircraft_name, args, clearness_index=1.0
        )
        real_result = _run_phase2_optimization(
            phase2_loiter_solar,
            aircraft_params,
            scenario_params,
            aircraft_name,
            args,
            clearness_index=REALISTIC_CLEARNESS_INDEX,
        )

        run_dir = _make_run_dir(args.aircraft, args.scenario, args.phase)
        _write_phase2_outputs(clear_result, real_result, run_dir, aircraft_name, args, aircraft_params)
        return run_dir

    from src.phases import phase3_loiter_3d

    # Corre-se a Fase tres a duas posicoes do sol, sol baixo e sol alto, ver a
    # nota de cabecalho de src/phases/phase3_loiter_3d.py, para mostrar onde o
    # ganho do pranchamento aparece. Cada posicao corre a varios numeros de
    # segmentos (convergencia de malha): o ganho so vale se estabilizar com o
    # refinamento da malha, ver _run_phase3_mesh_convergence.
    low_sun_mesh_rows = _run_phase3_mesh_convergence(
        phase3_loiter_3d, aircraft_params, scenario_params, aircraft_name, args, LOW_SUN_ELEVATION_DEG
    )
    high_sun_mesh_rows = _run_phase3_mesh_convergence(
        phase3_loiter_3d, aircraft_params, scenario_params, aircraft_name, args, HIGH_SUN_ELEVATION_DEG
    )

    low_sun_result = _finest_converged_result(low_sun_mesh_rows)
    high_sun_result = _finest_converged_result(high_sun_mesh_rows)

    run_dir = _make_run_dir(args.aircraft, args.scenario, args.phase)
    _write_phase3_outputs(
        low_sun_result, high_sun_result, low_sun_mesh_rows, high_sun_mesh_rows, run_dir, aircraft_name, args
    )
    return run_dir


def _make_run_dir(aircraft: str, scenario: str, phase: str) -> Path:
    # Path(...).stem limpa o nome quando aircraft ou scenario sao caminhos de
    # ficheiro em vez de nomes conhecidos, e evita criar subpastas indesejadas
    # dentro de results/.
    aircraft_tag = Path(aircraft).stem
    scenario_tag = Path(scenario).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_fase{phase}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_phase1_outputs(prob: om.Problem, run_dir: Path, aircraft_name: str, args: argparse.Namespace) -> None:
    """Escreve os estados e controlos ao longo do tempo, os graficos, e o resumo de energia."""
    phase_path = "traj.excursion"

    fields = {
        "time": "s",
        "x": "m",
        "h": "m",
        "v": "m/s",
        "gamma": "rad",
        "E": "J",
        "CL": None,
        "P": "W",
        "L": "N",
        "D": "N",
        "T": "N",
        "load_factor": None,
    }
    data = {}
    for name, units in fields.items():
        data[name] = prob.get_val(f"{phase_path}.timeseries.{name}", units=units).flatten()

    with open(run_dir / "timeseries.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields.keys())
        for row in zip(*data.values()):
            writer.writerow(row)

    r = data["x"][len(data["x"]) // 2]
    distance_to_loiter = r - np.abs(data["x"] - r)

    fig, (ax_traj, ax_power) = plt.subplots(2, 1, figsize=(8, 8))
    ax_traj.plot(distance_to_loiter, data["h"])
    ax_traj.set_xlabel("Distancia ao loiter [m]")
    ax_traj.set_ylabel("Altura [m]")
    ax_traj.set_title(f"Trajetoria da excursao, {aircraft_name}")
    ax_traj.grid(True)

    ax_power.plot(data["time"], data["P"])
    ax_power.set_xlabel("Tempo [s]")
    ax_power.set_ylabel("Potencia eletrica [W]")
    ax_power.set_title("Perfil de potencia")
    ax_power.grid(True)

    fig.tight_layout()
    fig.savefig(run_dir / "trajetoria_e_potencia.png", dpi=150)
    plt.close(fig)

    energy_consumed = float(data["E"][0] - data["E"][-1])
    summary = {
        "aircraft": aircraft_name,
        "phase": "1",
        "driver": args.driver,
        "duration_s": float(data["time"][-1]),
        "initial_energy_j": float(data["E"][0]),
        "final_energy_j": float(data["E"][-1]),
        "energy_consumed_j": energy_consumed,
    }
    with open(run_dir / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(f"Energia eletrica consumida: {energy_consumed:.1f} J")


def _write_phase0_outputs(report: dict, run_dir: Path, aircraft_name: str, aircraft_params: dict) -> None:
    """Escreve o perfil diario de irradiancia e de energia, e o balanco diario da Fase zero."""
    fields = ["time_h", "solar_irradiance_w_m2", "solar_power_w", "output_power_w", "battery_energy_j"]
    with open(run_dir / "perfil_diario.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row in zip(*(report[field] for field in fields)):
            writer.writerow(row)

    fig, (ax_irr, ax_energy) = plt.subplots(2, 1, figsize=(8, 8))
    ax_irr.plot(report["time_h"], report["solar_irradiance_w_m2"])
    ax_irr.set_xlabel("Hora solar local [h]")
    ax_irr.set_ylabel("Irradiancia global [W/m**2]")
    ax_irr.set_title(f"Perfil diario de irradiancia, ceu limpo, {aircraft_name}")
    ax_irr.grid(True)

    ax_energy.plot(report["time_h"], report["battery_energy_j"], label="Energia da bateria")
    ax_energy.axhline(report["reserve_energy_j"], color="red", linestyle="--", label="Reserva minima")
    ax_energy.set_xlabel("Hora solar local [h]")
    ax_energy.set_ylabel("Energia da bateria [J]")
    ax_energy.set_title("Perfil diario de energia")
    ax_energy.legend()
    ax_energy.grid(True)

    fig.tight_layout()
    fig.savefig(run_dir / "irradiancia_e_energia.png", dpi=150)
    plt.close(fig)

    # A autonomia publicada pela Parada fica so no resumo, como informacao de
    # fundo, ver a nota abaixo sobre a mudanca do alvo de validacao.
    # endurance_reference_b e opcional, nem todo ficheiro de aeronave o define.
    reference_a, _ = params.require_value(
        aircraft_params, "reference_performance.endurance_reference_a", aircraft_name=aircraft_name
    )
    try:
        reference_b, _ = params.require_value(
            aircraft_params, "reference_performance.endurance_reference_b", aircraft_name=aircraft_name
        )
    except params.ParameterError:
        reference_b = None

    cruise_power_nominal, _ = params.require_value(
        aircraft_params, "reference_performance.cruise_power_nominal", aircraft_name=aircraft_name
    )
    cruise_speed_nominal, _ = params.require_value(
        aircraft_params, "reference_performance.cruise_speed_nominal", aircraft_name=aircraft_name
    )

    summary = {
        "aircraft": aircraft_name,
        "phase": "0",
        "note": "Ceu limpo, kc igual a um, usado deliberadamente para a validacao, ver docs no topo do modulo",
        "validation_note": (
            "Alvos de validacao principais: pico de irradiancia, irradiacao diaria e potencia de "
            "cruzeiro, grandezas inequivocas verificadas de forma independente, ver "
            "src/phases/phase0_reproduce.py. A autonomia simulada e informativa, tempo maximo no ar "
            "a partir de uma descolagem ao amanhecer, definicao diferente da autonomia maxima "
            "limitada por armazenamento da Parada, por isso nao e diretamente comparavel as "
            "endurance_reference_a_h e endurance_reference_b_h abaixo."
        ),
        "peak_irradiance_w_m2": report["peak_irradiance_w_m2"],
        "peak_irradiance_reference_w_m2": report["peak_irradiance_reference_w_m2"],
        "daily_irradiation_kwh_m2": report["daily_irradiation_kwh_m2"],
        "daily_irradiation_reference_kwh_m2": report["daily_irradiation_reference_kwh_m2"],
        "cruise_power_nominal_w": cruise_power_nominal,
        "cruise_speed_nominal_m_s": cruise_speed_nominal,
        "launch_time_h": report["launch_time_h"],
        "endurance_simulated_h": report["endurance_simulated_h"],
        "persistent_flight": report["persistent_flight"],
        "endurance_reference_a_h": reference_a,
        "endurance_reference_b_h": reference_b,
        "initial_energy_j": report["initial_energy_j"],
        "reserve_energy_j": report["reserve_energy_j"],
        "final_energy_j": report["final_energy_j"],
        "daily_solar_energy_j": report["daily_solar_energy_j"],
        "daily_consumed_energy_j": report["daily_consumed_energy_j"],
        "daily_net_energy_j": report["daily_net_energy_j"],
    }
    with open(run_dir / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    if report["peak_irradiance_reference_w_m2"] is not None:
        print(
            f"Pico de irradiancia: {report['peak_irradiance_w_m2']:.1f} W/m2, "
            f"referencia: {report['peak_irradiance_reference_w_m2']:.1f} W/m2"
        )
    else:
        print(f"Pico de irradiancia: {report['peak_irradiance_w_m2']:.1f} W/m2, sem referencia no cenario")
    if report["daily_irradiation_reference_kwh_m2"] is not None:
        print(
            f"Irradiacao diaria: {report['daily_irradiation_kwh_m2']:.2f} kWh/m2/dia, "
            f"referencia: {report['daily_irradiation_reference_kwh_m2']:.2f} kWh/m2/dia"
        )
    else:
        print(f"Irradiacao diaria: {report['daily_irradiation_kwh_m2']:.2f} kWh/m2/dia, sem referencia no cenario")
    if report["persistent_flight"]:
        print(
            f"Autonomia simulada (informativo): voo persistente confirmado, a bateria nunca desce ate "
            f"a reserva, descolagem as {report['launch_time_h']:.2f} h"
        )
    else:
        print(
            f"Autonomia simulada (informativo, nao comparavel a Parada): "
            f"{report['endurance_simulated_h']:.2f} h, descolagem as {report['launch_time_h']:.2f} h"
        )


def _run_phase2_optimization(
    phase2_module,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str,
    args: argparse.Namespace,
    clearness_index: float,
) -> dict:
    """Monta e corre uma otimizacao da Fase dois com um kc explicito. Devolve os resultados essenciais."""
    prob, phase = phase2_module.build_phase2_problem(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        num_segments=args.num_segments,
        transcription_order=args.transcription_order,
        clearness_index=clearness_index,
    )
    prob.driver = build_driver(args.driver, args.optimizer)
    prob.setup()
    phase2_module.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name=aircraft_name)

    result = prob.run_driver()
    if not result.success:
        print(
            f"Aviso: o otimizador da Fase dois nao convergiu com kc={clearness_index}, "
            f"motivo: {result.exit_status}",
            file=sys.stderr,
        )

    phase_path = "traj.loiter"
    fields = {
        "time": "h",
        "v": "m/s",
        "CL": None,
        "E": "J",
        "E_margin": "J",
        "P_solar": "W",
        "P_out": "W",
        "solar_irradiance": "W/m**2",
        "load_factor": None,
    }
    data = {name: prob.get_val(f"{phase_path}.timeseries.{name}", units=units).flatten() for name, units in fields.items()}
    h_loiter = prob.get_val(f"{phase_path}.parameters:h", units="m").flatten()[0]

    reserve_energy_j, _ = params.require_value(
        aircraft_params, "battery.reserve_energy_e_res", aircraft_name=aircraft_name
    )

    # gross_energy_margin_j e o valor final do segundo estado: a margem de
    # energia liquida acumulada sem teto de capacidade, e o proprio objetivo da
    # otimizacao, ver a nota de cabecalho de src/phases/phase2_loiter_solar.py.
    # Indica de forma limpa se o balanco energetico diario e favoravel, sem o
    # vies da bateria cheia no arranque.
    gross_energy_margin_j = float(data["E_margin"][-1])

    # min_battery_energy_j e o minimo da energia real da bateria, com o teto de
    # capacidade, ao longo do dia. Comparado com a reserva, mostra se esse dia
    # fica sempre com folga acima da reserva minima: e o segundo indicador
    # limpo de persistencia. A antiga energia final menos inicial enganava,
    # porque a bateria arranca cheia e nunca passa do teto de capacidade, e essa
    # diferenca era sempre negativa ou nula mesmo com balanco energetico
    # favoravel, ver a nota de cabecalho deste modulo.
    min_battery_energy_j = float(np.min(data["E"]))
    battery_margin_over_reserve_j = min_battery_energy_j - float(reserve_energy_j)

    # Energia perdida por saturacao da bateria: a diferenca entre a margem
    # bruta, sem teto, e a variacao real da energia da bateria, com teto. E
    # sempre maior ou igual a zero, informacao util mantida do relatorio anterior.
    net_energy_j = float(data["E"][-1] - data["E"][0])
    energy_lost_to_capacity_j = gross_energy_margin_j - net_energy_j

    return {
        "success": bool(result.success),
        "clearness_index": clearness_index,
        "data": data,
        "altitude_h": float(h_loiter),
        "initial_energy_j": float(data["E"][0]),
        "final_energy_j": float(data["E"][-1]),
        "min_battery_energy_j": min_battery_energy_j,
        "reserve_energy_j": float(reserve_energy_j),
        "battery_margin_over_reserve_j": battery_margin_over_reserve_j,
        "gross_energy_margin_j": gross_energy_margin_j,
        "energy_lost_to_capacity_j": energy_lost_to_capacity_j,
    }


def _write_phase2_outputs(
    clear_result: dict,
    real_result: dict,
    run_dir: Path,
    aircraft_name: str,
    args: argparse.Namespace,
    aircraft_params: dict,
) -> None:
    """Escreve a trajetoria de ceu limpo e o resumo comparando ceu limpo e ceu real."""
    data = clear_result["data"]
    with open(run_dir / "timeseries_ceu_limpo.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(data.keys())
        for row in zip(*data.values()):
            writer.writerow(row)

    # Energia real da bateria, com o teto de capacidade, contra a mesma
    # trajetoria sem teto, energia inicial mais a margem bruta E_margin, ver a
    # nota de cabecalho de src/phases/phase2_loiter_solar.py. A diferenca visual
    # entre as duas curvas de ceu limpo e a energia solar perdida por saturacao
    # da bateria.
    gross_energy_clear = data["E"][0] + data["E_margin"]
    fig, (ax_energy, ax_control) = plt.subplots(2, 1, figsize=(8, 8))
    ax_energy.plot(data["time"], data["E"], label="Energia real, ceu limpo, kc=1")
    ax_energy.plot(data["time"], gross_energy_clear, linestyle="--", label="Margem bruta, sem teto, ceu limpo")
    ax_energy.plot(real_result["data"]["time"], real_result["data"]["E"], label=f"Energia real, ceu real, kc={real_result['clearness_index']}")
    ax_energy.set_xlabel("Hora solar local [h]")
    ax_energy.set_ylabel("Energia da bateria [J]")
    ax_energy.set_title(f"Fase dois, loiter solar otimizado, {aircraft_name}")
    ax_energy.legend()
    ax_energy.grid(True)

    ax_control.plot(data["time"], data["v"], label="v [m/s]")
    ax_control.plot(data["time"], data["CL"], label="CL")
    ax_control.set_xlabel("Hora solar local [h]")
    ax_control.set_title("Controlos otimizados, ceu limpo")
    ax_control.legend()
    ax_control.grid(True)

    fig.tight_layout()
    fig.savefig(run_dir / "energia_e_controlos.png", dpi=150)
    plt.close(fig)

    summary = {
        "aircraft": aircraft_name,
        "phase": "2",
        "driver": args.driver,
        "note": (
            "O ceu limpo, kc igual a um, e um limite otimista de energia disponivel. "
            "O ceu real climatologico, kc menor do que um, e o numero defensavel."
        ),
        "energy_note": (
            "gross_energy_margin_j e o objetivo otimizado, a margem de energia liquida "
            "acumulada sem teto de capacidade, o indicador limpo de balanco energetico "
            "diario favoravel ou nao. min_battery_energy_j e battery_margin_over_reserve_j "
            "mostram o minimo da energia real da bateria, com o teto de capacidade, face a "
            "reserva minima, se a minima fica acima da reserva com folga, o voo persistente "
            "e viavel nesse dia. energy_lost_to_capacity_j e a diferenca entre a margem "
            "bruta e a variacao real da energia da bateria, sempre maior ou igual a zero, "
            "mostra quanta energia solar se perde por a bateria pequena nao a conseguir "
            "guardar, ver a nota de cabecalho de src/phases/phase2_loiter_solar.py."
        ),
        "clear_sky_kc_1": {
            "success": clear_result["success"],
            "altitude_h_m": clear_result["altitude_h"],
            "initial_energy_j": clear_result["initial_energy_j"],
            "final_energy_j": clear_result["final_energy_j"],
            "min_battery_energy_j": clear_result["min_battery_energy_j"],
            "reserve_energy_j": clear_result["reserve_energy_j"],
            "battery_margin_over_reserve_j": clear_result["battery_margin_over_reserve_j"],
            "gross_energy_margin_j": clear_result["gross_energy_margin_j"],
            "energy_lost_to_capacity_j": clear_result["energy_lost_to_capacity_j"],
            "persistent_flight": clear_result["battery_margin_over_reserve_j"] >= 0.0
            and clear_result["gross_energy_margin_j"] >= 0.0,
        },
        "realistic_sky": {
            "success": real_result["success"],
            "clearness_index_kc": real_result["clearness_index"],
            "altitude_h_m": real_result["altitude_h"],
            "initial_energy_j": real_result["initial_energy_j"],
            "final_energy_j": real_result["final_energy_j"],
            "min_battery_energy_j": real_result["min_battery_energy_j"],
            "reserve_energy_j": real_result["reserve_energy_j"],
            "battery_margin_over_reserve_j": real_result["battery_margin_over_reserve_j"],
            "gross_energy_margin_j": real_result["gross_energy_margin_j"],
            "energy_lost_to_capacity_j": real_result["energy_lost_to_capacity_j"],
            "persistent_flight": real_result["battery_margin_over_reserve_j"] >= 0.0
            and real_result["gross_energy_margin_j"] >= 0.0,
        },
    }
    with open(run_dir / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(
        f"Ceu limpo, kc=1: margem bruta {clear_result['gross_energy_margin_j']:.1f} J, "
        f"energia minima da bateria {clear_result['min_battery_energy_j']:.1f} J, "
        f"folga acima da reserva {clear_result['battery_margin_over_reserve_j']:.1f} J, "
        f"perdido por saturacao da bateria {clear_result['energy_lost_to_capacity_j']:.1f} J, "
        f"altura de loiter {clear_result['altitude_h']:.1f} m"
    )
    print(
        f"Ceu real, kc={real_result['clearness_index']}: margem bruta {real_result['gross_energy_margin_j']:.1f} J, "
        f"energia minima da bateria {real_result['min_battery_energy_j']:.1f} J, "
        f"folga acima da reserva {real_result['battery_margin_over_reserve_j']:.1f} J, "
        f"perdido por saturacao da bateria {real_result['energy_lost_to_capacity_j']:.1f} J, "
        f"altura de loiter {real_result['altitude_h']:.1f} m"
    )


# Numeros de segmentos da convergencia de malha da Fase tres: o ganho do
# pranchamento so vale se estabilizar com o refinamento da malha.
MESH_CONVERGENCE_NUM_SEGMENTS = (10, 16, 24)


def _run_phase3_optimization(
    phase3_module,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str,
    args: argparse.Namespace,
    elevation_deg: float,
    num_segments: int | None = None,
    warm_start_solution: dict | None = None,
) -> dict:
    """Monta e corre a orbita de pranchamento otimo da Fase tres a uma elevacao solar alvo.

    A hora solar local fixa obtem-se invertendo a elevacao alvo para o dia e a
    latitude do cenario, ver solar.time_for_target_elevation. Se num_segments
    for omitido usa args.num_segments; _run_phase3_mesh_convergence chama esta
    funcao varias vezes com valores diferentes. warm_start_solution, se dado,
    substitui a estimativa inicial habitual (ver phase3_module.set_initial_guess)
    pela solucao ja convergida de outra malha, o refinamento sucessivo de malha.

    Devolve os resultados essenciais. gain_j so se calcula, com a verificacao de
    sanidade de phase3_module.bank_gain_j, quando o otimizador convergiu: um
    ganho calculado sobre uma solucao nao convergida nao significa nada.
    """
    from src.physics import solar

    resolved_num_segments = num_segments if num_segments is not None else args.num_segments

    sc = phase3_module._scenario_constants(scenario_params)
    day_of_year = solar.day_of_year_from_date(sc["date"])
    t_solar_hours = solar.time_for_target_elevation(
        day_of_year, np.radians(sc["latitude"]), np.radians(elevation_deg), morning=True
    )
    duration_s = phase3_module._fixed_duration_s(sc)

    prob, phase, reference = phase3_module.build_phase3_problem(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        t_solar_hours=t_solar_hours,
        num_segments=resolved_num_segments,
        transcription_order=args.transcription_order,
    )
    prob.driver = build_driver(args.driver, args.optimizer)
    # O ganho medido pela Fase tres e uma fracao pequena da energia liquida da
    # volta, por isso precisa de uma tolerancia mais apertada do que a das
    # outras fases. A orbita de forma livre e mais nao linear do que a
    # formulacao anterior e precisa de mais iteracoes, ver a nota de cabecalho
    # de src/phases/phase3_loiter_3d.py. A restricao de zona fica ativa ao
    # longo de um arco inteiro da orbita otima e nao so num ponto: sao varias
    # restricoes simultaneamente ativas, que o IPOPT demora muitas iteracoes a
    # polir ate a tolerancia apertada por defeito. hessian_approximation
    # limited-memory acelera cada iteracao, ja que o OpenMDAO so fornece
    # derivadas de primeira ordem ao driver. O par acceptable_tol /
    # acceptable_iter deixa o IPOPT aceitar um ponto pratico, fisicamente
    # sensato, em vez de insistir em polir a violacao de restricao ate ao ruido
    # numerico junto ao limite da zona, o que podia levar milhares de iteracoes
    # sem mudar o ganho de forma apreciavel.
    if args.driver == "scipy":
        prob.driver.options["tol"] = 1e-11
        prob.driver.options["maxiter"] = 500
    elif args.driver == "pyoptsparse" and prob.driver.options["optimizer"] == "IPOPT":
        prob.driver.opt_settings["tol"] = 1e-6
        prob.driver.opt_settings["max_iter"] = 4000
        prob.driver.opt_settings["print_level"] = 0
        prob.driver.opt_settings["hessian_approximation"] = "limited-memory"
        prob.driver.opt_settings["acceptable_tol"] = 1e-4
        prob.driver.opt_settings["acceptable_iter"] = 5
        prob.driver.opt_settings["hessian_approximation"] = "limited-memory"

    prob.setup()
    if warm_start_solution is not None:
        phase3_module.set_initial_guess_from_solution(
            prob, phase, scenario_params, t_solar_hours, duration_s, warm_start_solution
        )
    else:
        phase3_module.set_initial_guess(prob, phase, scenario_params, t_solar_hours, reference)

    result = prob.run_driver()
    if not result.success:
        print(
            f"Aviso: o otimizador da Fase tres nao convergiu a elevacao solar {elevation_deg} graus, "
            f"{resolved_num_segments} segmentos, motivo: {result.exit_status}",
            file=sys.stderr,
        )

    phase_path = "traj.loiter3d"
    fields = {
        "time": "s",
        "x": "m",
        "y": "m",
        "psi": "rad",
        "phi": "rad",
        "v": "m/s",
        "E": "J",
        "P_solar": "W",
        "P_out": "W",
        "P_net": "W",
        "CL": None,
        "load_factor": None,
    }
    data = {
        name: prob.get_val(f"{phase_path}.timeseries.{name}", units=units).flatten() for name, units in fields.items()
    }

    optimized_net_energy_j = phase3_module.optimized_net_energy_j(prob)
    # gain_j so se calcula com a solucao convergida: um ganho sobre uma solucao
    # nao convergida nao e fiavel, ver a nota de cabecalho desta funcao.
    # bank_gain_j levanta um erro claro se, mesmo convergida, a energia
    # otimizada ficar abaixo da referencia para alem da tolerancia, a asercao de
    # sanidade da comparacao. Um otimizador local, mesmo a arrancar de um ponto
    # admissivel, nao promete encontrar um otimo local pelo menos tao bom. Aqui
    # isso conta como ganho invalido para esta malha e nao como erro fatal da
    # corrida inteira: _run_phase3_mesh_convergence trata-o como uma malha sem
    # ganho fiavel, tal como uma nao convergencia, e tenta o refinamento
    # sucessivo antes de desistir dela.
    gain_j = None
    if result.success:
        try:
            gain_j = phase3_module.bank_gain_j(prob, reference)
        except RuntimeError as exc:
            print(
                f"Aviso: a malha de {resolved_num_segments} segmentos, elevacao solar "
                f"{elevation_deg} graus, convergiu para um otimo local pior do que a "
                f"referencia, ganho invalido nesta malha: {exc}",
                file=sys.stderr,
            )

    return {
        "success": bool(result.success),
        "elevation_deg": elevation_deg,
        "t_solar_hours": t_solar_hours,
        "num_segments": resolved_num_segments,
        "duration_s": duration_s,
        "data": data,
        "optimized_net_energy_j": optimized_net_energy_j,
        "reference": reference,
        "gain_j": gain_j,
        "prob": prob,
    }


def _run_phase3_mesh_convergence(
    phase3_module,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str,
    args: argparse.Namespace,
    elevation_deg: float,
    mesh_sizes: tuple[int, ...] = MESH_CONVERGENCE_NUM_SEGMENTS,
) -> list[dict]:
    """Corre a Fase tres a varios numeros de segmentos e reporta o ganho a cada malha.

    Malhas em ordem crescente. Uma malha so produz um ganho utilizavel se o
    driver convergir E a verificacao de sanidade passar (gain_j diferente de
    None), ver _run_phase3_optimization. Um driver que reporta sucesso mas
    converge para um otimo local pior do que a referencia conta aqui como tao
    inutilizavel quanto uma nao convergencia. Nesse caso tenta-se de novo a
    partir da solucao ja convergida, com ganho valido, da malha anterior mais
    grosseira, interpolada para a malha nova (refinamento sucessivo), ver
    phase3_module.set_initial_guess_from_solution. Devolve uma lista de
    resultados, um por malha, cada um com "success", o estado bruto do driver,
    e "gain_j"/"gain_pct", None quando a malha nao produziu um ganho fiavel
    mesmo depois do refinamento sucessivo.
    """
    results = []
    previous_valid = None
    for num_segments in mesh_sizes:
        result = _run_phase3_optimization(
            phase3_module, aircraft_params, scenario_params, aircraft_name, args, elevation_deg,
            num_segments=num_segments,
        )
        if result["gain_j"] is None and previous_valid is not None:
            warm_start_solution = phase3_module.extract_solution_state(
                previous_valid["prob"], previous_valid["duration_s"]
            )
            print(
                f"Aviso: malha de {num_segments} segmentos nao produziu um ganho fiavel a partir "
                f"da estimativa habitual, a tentar de novo com a solucao da malha de "
                f"{previous_valid['num_segments']} segmentos como estimativa inicial, "
                "refinamento sucessivo.",
                file=sys.stderr,
            )
            result = _run_phase3_optimization(
                phase3_module, aircraft_params, scenario_params, aircraft_name, args, elevation_deg,
                num_segments=num_segments, warm_start_solution=warm_start_solution,
            )

        reference_energy = result["reference"]["net_energy_j"]
        gain_pct = (
            100.0 * result["gain_j"] / abs(reference_energy)
            if result["gain_j"] is not None and reference_energy != 0.0
            else None
        )
        results.append({**result, "gain_pct": gain_pct})
        if result["gain_j"] is not None:
            previous_valid = result
    return results


def _finest_converged_result(mesh_results: list[dict]) -> dict:
    """Escolhe a malha mais fina com um ganho valido, para os graficos e o CSV detalhado da Fase tres.

    "Valida" aqui e gain_j not None: o driver convergiu E a verificacao de
    sanidade passou, ver _run_phase3_optimization. Se nenhuma malha produziu um
    ganho valido, usa a mais fina disponivel para a corrida nao ficar sem
    saida, mas a tabela de convergencia no resumo deixa claro que nenhuma malha
    e fiavel nesse caso.
    """
    valid = [r for r in mesh_results if r["gain_j"] is not None]
    if valid:
        return valid[-1]
    return mesh_results[-1]


def _describe_mesh_convergence(mesh_results: list[dict]) -> dict:
    """Decide se o ganho do pranchamento estabilizou com o refinamento da malha.

    Sao precisas duas condicoes para chamar o ganho real. Primeira: a diferenca
    relativa entre os ganhos das duas malhas convergidas mais finas tem de ser
    pequena, tipicamente bem abaixo de cem por cento, e o sinal tem de se
    manter, ou seja o ganho estabiliza em vez de saltar ou trocar de sinal.
    Segunda: o valor estabilizado tem de ficar acima do ruido numerico do
    proprio driver, GAIN_NOISE_FLOOR_PCT abaixo. Um ganho que estabiliza mas
    fica na ordem de 0.001% da energia de referencia, por exemplo, nao se
    distingue do ruido so por ser estavel entre malhas. Se houver menos de duas
    malhas convergidas para comparar, ou qualquer uma das condicoes falhar, a
    conclusao honesta e que o ganho nao se distingue do ruido de discretizacao,
    ver a nota de cabecalho de _write_phase3_outputs.
    """
    converged = [r for r in mesh_results if r["gain_j"] is not None]
    if len(converged) < 2:
        finest = converged[-1] if converged else None
        return {
            "stabilized": False,
            "finest_converged_num_segments": finest["num_segments"] if finest else None,
            "finest_converged_gain_j": finest["gain_j"] if finest else None,
            "finest_converged_gain_pct": finest["gain_pct"] if finest else None,
            "conclusion": (
                "Menos de duas malhas convergiram nesta posicao do sol: nao e possivel avaliar "
                "se o ganho estabiliza com o refinamento da malha, o ganho reportado nao e fiavel."
            ),
        }

    gain_a, gain_b = converged[-2]["gain_j"], converged[-1]["gain_j"]
    same_sign = (gain_a >= 0.0) == (gain_b >= 0.0)
    scale = max(abs(gain_a), abs(gain_b), 1e-9)
    relative_change = abs(gain_b - gain_a) / scale
    # Tolerancia larga, trinta por cento: aqui so interessa distinguir
    # estabilizacao de um salto ou troca de sinal franca, e nao uma convergencia
    # numerica apertada, ver a nota de cabecalho.
    mesh_stable = same_sign and relative_change < 0.3
    finest = converged[-1]
    # Piso de ruido: 0.1% da energia de referencia, uma ordem de grandeza acima
    # da tolerancia aceitavel do IPOPT (acceptable_tol 1e-4 relativo, ver
    # _run_phase3_optimization), que e a magnitude tipica do ruido numerico do
    # proprio driver perto do otimo.
    GAIN_NOISE_FLOOR_PCT = 0.1
    above_noise_floor = finest["gain_pct"] is not None and abs(finest["gain_pct"]) > GAIN_NOISE_FLOOR_PCT
    stabilized = mesh_stable and above_noise_floor

    if stabilized:
        conclusion = (
            f"O ganho do pranchamento estabiliza com o refinamento da malha, acima do ruido "
            f"numerico: o beneficio do pranchamento assimetrico e real, {finest['gain_j']:.2f} J "
            f"({finest['gain_pct']:.2f}% da referencia) na malha mais fina que convergiu, "
            f"{finest['num_segments']} segmentos."
        )
    elif mesh_stable and not above_noise_floor:
        conclusion = (
            f"O ganho estabiliza entre malhas mas fica na ordem do ruido numerico de "
            f"discretizacao, {finest['gain_j']:.3f} J ({finest['gain_pct']:.4f}% da referencia) "
            f"na malha mais fina que convergiu, bem abaixo do piso de {GAIN_NOISE_FLOOR_PCT}%: o "
            "beneficio do pranchamento assimetrico nao e distinguivel de zero nesta formulacao, "
            "provavelmente porque o custo de arrasto de pranchar cancela o ganho solar num loiter "
            "de volta coordenada."
        )
    else:
        conclusion = (
            "O ganho do pranchamento nao estabiliza com o refinamento da malha, muda de "
            "magnitude ou de sinal entre malhas: nao e distinguivel do ruido numerico de "
            "discretizacao nesta formulacao, provavelmente porque o custo de arrasto de "
            "pranchar cancela o ganho solar num loiter de volta coordenada."
        )

    return {
        "stabilized": stabilized,
        "finest_converged_num_segments": finest["num_segments"],
        "finest_converged_gain_j": finest["gain_j"],
        "finest_converged_gain_pct": finest["gain_pct"],
        "conclusion": conclusion,
    }


def _write_phase3_outputs(
    low_sun_result: dict,
    high_sun_result: dict,
    low_sun_mesh_rows: list[dict],
    high_sun_mesh_rows: list[dict],
    run_dir: Path,
    aircraft_name: str,
    args: argparse.Namespace,
) -> None:
    """Escreve as trajetorias das duas posicoes do sol, a convergencia de malha, e o resumo honesto do ganho.

    low_sun_result e high_sun_result sao os resultados da malha mais fina que
    convergiu em cada posicao do sol, ver _finest_converged_result, e servem
    para o CSV detalhado e os graficos. low_sun_mesh_rows e high_sun_mesh_rows
    sao a corrida completa a varias malhas. O resumo reporta o ganho de cada
    malha numa tabela e a conclusao sobre se o ganho estabiliza, ver
    _describe_mesh_convergence, sem a forcar num sentido ou noutro.
    """
    tagged_results = [(low_sun_result, "sol_baixo"), (high_sun_result, "sol_alto")]

    for result, tag in tagged_results:
        data = result["data"]
        with open(run_dir / f"timeseries_{tag}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(data.keys())
            for row in zip(*data.values()):
                writer.writerow(row)

    fig, (ax_bank, ax_energy) = plt.subplots(2, 1, figsize=(8, 8))
    for result, tag in tagged_results:
        data = result["data"]
        label = f"{tag.replace('_', ' ')}, {result['elevation_deg']:.0f} graus"
        ax_bank.plot(data["time"], np.degrees(data["phi"]), label=label)
    ax_bank.set_xlabel("Tempo [s]")
    ax_bank.set_ylabel("Angulo de pranchamento [graus]")
    ax_bank.set_title(f"Fase tres, perfil de pranchamento otimo, {aircraft_name}")
    ax_bank.legend()
    ax_bank.grid(True)

    for result, tag in tagged_results:
        data = result["data"]
        label = f"{tag.replace('_', ' ')}, {result['elevation_deg']:.0f} graus"
        ax_energy.plot(data["time"], data["E"], label=label)
    ax_energy.set_xlabel("Tempo [s]")
    ax_energy.set_ylabel("Energia da bateria [J]")
    ax_energy.set_title("Energia ao longo da volta otimizada")
    ax_energy.legend()
    ax_energy.grid(True)

    fig.tight_layout()
    fig.savefig(run_dir / "pranchamento_e_energia.png", dpi=150)
    plt.close(fig)

    def _summarize(result: dict) -> dict:
        return {
            "success": result["success"],
            "elevation_deg": result["elevation_deg"],
            "t_solar_hours": result["t_solar_hours"],
            "num_segments": result["num_segments"],
            "optimized_net_energy_j": result["optimized_net_energy_j"],
            "reference_net_energy_j": result["reference"]["net_energy_j"],
            "reference_net_energy_j_analytic": result["reference"]["net_energy_j_analytic"],
            "reference_bank_angle_deg": float(np.degrees(result["reference"]["phi_rad"])),
            "reference_speed_m_s": result["reference"]["v"],
            "gain_j": result["gain_j"],
        }

    def _mesh_table(mesh_rows: list[dict]) -> list[dict]:
        return [
            {
                "num_segments": row["num_segments"],
                # driver_converged e o estado bruto do driver (optimizer_success);
                # gain_valid e driver_converged E a verificacao de sanidade, ver
                # _run_phase3_optimization. Um driver que reporta sucesso mas
                # converge para um otimo pior do que a referencia tem
                # driver_converged True e gain_valid False.
                "driver_converged": row["success"],
                "gain_valid": row["gain_j"] is not None,
                "optimized_net_energy_j": row["optimized_net_energy_j"],
                "reference_net_energy_j": row["reference"]["net_energy_j"],
                "gain_j": row["gain_j"],
                "gain_pct": row["gain_pct"],
            }
            for row in mesh_rows
        ]

    low_sun_convergence = _describe_mesh_convergence(low_sun_mesh_rows)
    high_sun_convergence = _describe_mesh_convergence(high_sun_mesh_rows)

    summary = {
        "aircraft": aircraft_name,
        "phase": "3",
        "driver": args.driver,
        "note": (
            "Cada posicao do sol otimiza uma unica volta de loiter fechada, duracao fixa, "
            "contra uma volta de referencia de pranchamento minimo constante na mesma duracao, "
            "calculada na MESMA malha de colocacao, quadratura e ODE da orbita otimizada, ver "
            "solve_reference_on_mesh e a nota de cabecalho de src/phases/phase3_loiter_3d.py. "
            "gain_j e a diferenca de energia liquida por volta entre a orbita de pranchamento "
            "otimo e a volta de referencia; so vale se estabilizar com o refinamento da malha, "
            "ver mesh_convergence e as conclusoes abaixo."
        ),
        "sol_baixo": _summarize(low_sun_result),
        "sol_alto": _summarize(high_sun_result),
        "mesh_convergence": {
            "sol_baixo": {"malhas": _mesh_table(low_sun_mesh_rows), **low_sun_convergence},
            "sol_alto": {"malhas": _mesh_table(high_sun_mesh_rows), **high_sun_convergence},
        },
        "gain_maior_a_sol_baixo": (
            low_sun_convergence["finest_converged_gain_j"] is not None
            and high_sun_convergence["finest_converged_gain_j"] is not None
            and low_sun_convergence["finest_converged_gain_j"] > high_sun_convergence["finest_converged_gain_j"]
        ),
    }
    with open(run_dir / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")

    for label, mesh_rows, convergence in (
        ("Sol baixo", low_sun_mesh_rows, low_sun_convergence),
        ("Sol alto", high_sun_mesh_rows, high_sun_convergence),
    ):
        elevation_deg = mesh_rows[0]["elevation_deg"]
        print(f"{label}, {elevation_deg:.0f} graus, convergencia de malha:")
        print(f"  {'segmentos':>10} {'driver':>8} {'ganho valido':>13} {'ganho [J]':>12} {'ganho [%]':>10}")
        for row in mesh_rows:
            gain_str = f"{row['gain_j']:.2f}" if row["gain_j"] is not None else "n/d"
            gain_pct_str = f"{row['gain_pct']:.2f}" if row["gain_pct"] is not None else "n/d"
            print(
                f"  {row['num_segments']:>10} {str(row['success']):>8} "
                f"{str(row['gain_j'] is not None):>13} {gain_str:>12} {gain_pct_str:>10}"
            )
        print(f"  Conclusao: {convergence['conclusion']}")


if __name__ == "__main__":
    run()

"""Bloco D do estudo de viabilidade: tempo de resposta.

Ferramenta complementar, fora da escada de fidelidade, tal como
src/sim/battery_sizing.py e src/sim/excursion_forward.py: reutiliza a
fisica ja existente no motor em vez de a duplicar. Nao monta nenhum
problema de otimizacao novo.

A frase de topo do estudo e "N drones em M zonas garantem resposta em
menos de T minutos, dado um raio de excursao r". Este modulo trata do
T e da forma como ele depende de r e da hora do dia. O empilhamento de
M zonas e a sintese final do numero de drones ficam para o Bloco C e
para a sintese de topo, nao sao feitos aqui.

Para um drone em loiter no centro de uma zona, alertado para um alvo a
uma distancia de solo r, o tempo de resposta e

    T(r) = t_comando + t_transito(r)

- t_comando, a latencia de radio: o tempo entre o alerta ser emitido e
  a ordem chegar ao drone e ser reconhecida. Entra por um campo novo do
  cenario, response.command_latency_s, constante, marcado ESTIMATIVA. A
  versao atual nao modela um termo dependente do alcance, ligacao direta
  contra retransmissao, fica como refinamento futuro.
- t_transito(r), o tempo de voo do loiter ate a vertical do alvo.
  Calculado por integracao para a frente, reutilizando
  excursion_forward.simulate_excursion com um perfil de controlo de
  arranque, dash_control_profile abaixo: a ida e voada nivelada, a
  altura de loiter, a uma velocidade de dash, fracao de v_max, em vez da
  velocidade de loiter. t_transito e o instante em que a distancia
  percorrida x atinge r. A observacao e feita a altura de loiter; a
  descida ate a altura de observacao reduzida, para confirmacao, e uma
  fase seguinte que nao entra no tempo de resposta.

## O compromisso que o Bloco D expoe

Voar mais depressa encurta T mas gasta mais energia por excursao, o que
reduz quantas excursoes o drone consegue fazer de noite: de dia o
balanco solar cobre o consumo, de noite cada excursao come a margem de
persistencia diaria. Por isso o modulo varre a velocidade de dash e
reporta, para cada uma:

- t_transito(r) e T(r);
- a energia de uma excursao completa a essa velocidade de dash, ida em
  dash ate a vertical do alvo e regresso a estacao a velocidade de
  loiter, ambos os trocos nivelados a altura de loiter;
- a capacidade de excursoes noturnas, o piso da margem de persistencia
  diaria a dividir pela energia dessa excursao, reutilizando
  battery_sizing._daily_persistence_margin_j e o modelo de bateria
  acoplada a massa ja existente. A margem de persistencia nao depende da
  velocidade de dash, so do balanco solar do loiter, e calculada uma vez.

Quando a velocidade de dash se aproxima da velocidade de loiter, o
perfil de dash reduz-se a uma ida e volta niveladas a velocidade de
loiter: t_transito reaproxima-se de r a dividir pela velocidade de
loiter, verificado em tests/test_response_time.py.

Nota sobre plataformas com pouca margem de propulsao. Numa aeronave
solar a potencia maxima e apenas moderadamente acima da de cruzeiro,
por isso a velocidade de dash util satura cedo: acima da velocidade que
power_max sustenta em voo nivelado, pedir mais velocidade de dash nao
muda nada, o drone ja voa a potencia maxima. O varrimento mostra esse
patamar e o resultado assinala-o em dash_power_saturated.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from src.io import params
from src.sim import battery_sizing
from src.sim import excursion_forward as xf


def _aircraft_envelope(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Velocidades minima e maxima do envelope de voo, para limitar a velocidade de dash."""

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    return {"v_min": rv("flight_envelope.v_min"), "v_max": rv("flight_envelope.v_max")}


def _response_scenario_constants(scenario_params: dict) -> dict:
    """Parametros de cenario proprios do Bloco D, alem dos ja lidos por excursion_forward."""

    def rv(path):
        value, _ = params.require_value(scenario_params, path)
        return value

    return {
        "command_latency_s": rv("response.command_latency_s"),
        "dash_speed_fraction": rv("response.dash_speed_fraction"),
    }


def dash_control_profile(ac: dict, sc: dict, dash_speed: float) -> "xf.ControlFn":
    """Perfil de controlo de arranque, prescrito em funcao da distancia percorrida x.

    Dois trocos, ambos de voo nivelado a altura de loiter, o CL sempre no
    equilibrio de voo nivelado a velocidade instantanea, realimentado
    pelo estado, para a sustentacao igualar o peso e a altura se manter
    estavel sem degraus de CL:

    - Ida em dash, x menor que r: a potencia fixa-se na potencia de voo
      nivelado a velocidade de dash. Por construcao dessa potencia, a
      velocidade converge para a velocidade de dash e mantem-se, sem
      sobre-elongacao em regime permanente. Se a potencia de voo nivelado
      a velocidade de dash exceder a potencia maxima da aeronave, fica
      saturada em power_max e a velocidade estabiliza abaixo da pedida, a
      velocidade que power_max sustenta, ver dash_power_saturated em
      response_time_breakdown.
    - Regresso a estacao, x maior ou igual a r: a potencia baixa para a
      de voo nivelado a velocidade de loiter, o drone desacelera do dash
      de volta a velocidade de loiter e regressa nivelado.

    A observacao do alvo e feita a altura de loiter. A descida ate a
    altura de observacao reduzida, para confirmacao do foco, e uma fase
    seguinte que o Bloco D nao conta no tempo de resposta, ver a nota de
    cabecalho do modulo e observed_below_h_obs no resultado. Este perfil
    de dash e portanto distinto do perfil por omissao de
    src/sim/excursion_forward.py, que desce ao ponto de observacao e
    volta a subir: mede a manobra de resposta, chegar depressa a
    vertical do alvo, nao a excursao de vigilancia de rotina.

    dash_speed e clipado ao intervalo [speed_v_loiter, v_max] pelo
    chamador, ver response_time_speed_sweep.
    """
    r = sc["radius_r"]
    v_loiter = sc["speed_v_loiter"]

    p_trim_loiter = xf._level_flight_power(ac, v_loiter, xf._level_flight_trim_cl(ac, v_loiter))
    p_dash = xf._level_flight_power(ac, dash_speed, xf._level_flight_trim_cl(ac, dash_speed))

    def control_fn(t: float, y: np.ndarray) -> tuple:
        x = y[xf.IDX_X]
        v = y[xf.IDX_V]
        return xf._level_flight_trim_cl(ac, v), (p_dash if x < r else p_trim_loiter)

    return control_fn


def transit_time_s(result: dict, r: float) -> float:
    """Instante em que a distancia percorrida x atinge o raio de excursao r.

    result e o dicionario devolvido por excursion_forward.simulate_excursion.
    x cresce de forma monotona de 0 a 2r ao longo da excursao, por isso
    basta interpolar o tempo no valor x igual a r. Levanta ValueError se
    a trajetoria nunca chega a r, sinal de um perfil de controlo que nao
    fecha a ida.
    """
    x = np.asarray(result["x"], dtype=float)
    t = np.asarray(result["t"], dtype=float)
    if x[-1] < r:
        raise ValueError(
            f"A excursao nao chegou ao alvo: x maximo {x[-1]:.1f} m, raio pedido {r:.1f} m. "
            "Perfil de controlo de dash fisicamente inconsistente ou raio maior do que 2r."
        )
    return float(np.interp(r, x, t))


def response_time_breakdown(
    aircraft_params: dict,
    scenario_params: dict,
    dash_speed: float,
    aircraft_name: str = "",
    persistence_margin_j: float | None = None,
) -> dict:
    """Decompoe o tempo de resposta a uma velocidade de dash, e a capacidade de excursoes noturnas.

    persistence_margin_j, se dado, evita repetir a simulacao de balanco
    de energia diario da Fase zero, que nao depende da velocidade de
    dash, ver a nota de cabecalho do modulo. Se None, e calculada aqui
    por battery_sizing._daily_persistence_margin_j.
    """
    ac = xf._aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = xf._scenario_constants(scenario_params)
    rc = _response_scenario_constants(scenario_params)

    r = sc["radius_r"]
    h_obs = sc["observation_altitude_h_obs"]

    profile = dash_control_profile(ac, sc, dash_speed)
    result = excursion_forward_simulate(aircraft_params, scenario_params, profile, aircraft_name)

    t_transit = transit_time_s(result, r)
    x = np.asarray(result["x"], dtype=float)
    h = np.asarray(result["h"], dtype=float)
    v = np.asarray(result["v"], dtype=float)
    altitude_at_arrival = float(np.interp(r, x, h))
    speed_at_arrival = float(np.interp(r, x, v))

    excursion_energy_j = float(result["E"][0] - result["E"][-1])

    if persistence_margin_j is None:
        persistence_margin_j = battery_sizing._daily_persistence_margin_j(
            aircraft_params, scenario_params, aircraft_name=aircraft_name
        )

    night_excursion_capacity = (
        int(math.floor(persistence_margin_j / excursion_energy_j))
        if persistence_margin_j > 0.0 and excursion_energy_j > 0.0
        else 0
    )

    command_latency_s = rc["command_latency_s"]
    response_time_s = command_latency_s + t_transit

    envelope = _aircraft_envelope(aircraft_params, aircraft_name=aircraft_name)

    # Potencia de voo nivelado exigida para manter a velocidade de dash
    # comandada, sem o teto de power_max. Quando ultrapassa power_max, a
    # potencia comandada satura e a velocidade de dash pedida deixa de ser
    # atingivel: o drone voa a potencia maxima e a uma velocidade menor,
    # dada por speed_at_arrival_m_s. Acima dessa velocidade limitada pela
    # potencia, aumentar a velocidade de dash pedida nao muda nada, ver o
    # patamar no varrimento de velocidade.
    cl_dash = xf._level_flight_trim_cl(ac, dash_speed)
    cd_dash = ac["cd0"] + ac["induced_drag_factor_k"] * cl_dash**2
    d_dash = 0.5 * ac["air_density"] * dash_speed**2 * ac["wing_area"] * cd_dash
    dash_power_required_w = d_dash * dash_speed / ac["propulsive_efficiency"]
    dash_power_saturated = bool(dash_power_required_w > ac["power_max"])

    return {
        "dash_speed_m_s": float(dash_speed),
        "dash_speed_fraction_of_v_max": float(dash_speed / envelope["v_max"]),
        "dash_power_required_w": float(dash_power_required_w),
        "power_max_w": float(ac["power_max"]),
        "dash_power_saturated": dash_power_saturated,
        "command_latency_s": float(command_latency_s),
        "transit_time_s": float(t_transit),
        "response_time_s": float(response_time_s),
        "response_time_min": float(response_time_s / 60.0),
        "radius_r_m": float(r),
        "altitude_at_arrival_m": altitude_at_arrival,
        "speed_at_arrival_m_s": speed_at_arrival,
        # A ida em dash e nivelada a altura de loiter, por isso o drone
        # chega a vertical do alvo a essa altura, acima da altura de
        # observacao reduzida do cenario. observed_below_h_obs fica falso
        # e sinaliza que falta ainda a descida de confirmacao do foco, a
        # fase seguinte que o Bloco D nao conta no tempo de resposta, ver
        # a nota de cabecalho do modulo.
        "observation_altitude_h_obs_m": float(h_obs),
        "observed_below_h_obs": bool(altitude_at_arrival <= h_obs),
        "excursion_energy_j": excursion_energy_j,
        "daily_persistence_margin_j": float(persistence_margin_j),
        "night_excursion_capacity": night_excursion_capacity,
        "reached_target": bool(result.get("reached_loiter", True)),
    }


def excursion_forward_simulate(aircraft_params, scenario_params, profile, aircraft_name):
    """Encapsula a chamada a excursion_forward.simulate_excursion com um perfil dado.

    Isolada numa funcao so para o teste poder substitui-la por um duplo
    leve quando quer exercitar a logica de tempo de resposta sem pagar a
    integracao completa da excursao.
    """
    return xf.simulate_excursion(
        aircraft_params, scenario_params, control_profile=profile, aircraft_name=aircraft_name
    )


def response_time_speed_sweep(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    dash_speeds: np.ndarray | None = None,
    num_points: int = 8,
    persistence_margin_j: float | None = None,
) -> list[dict]:
    """Varre a velocidade de dash e devolve o compromisso tempo de resposta contra excursoes noturnas.

    Por omissao varre da velocidade de loiter do cenario ate noventa e
    oito por cento de v_max, num_points pontos. A margem de persistencia
    diaria e calculada uma unica vez, aqui ou pelo chamador via
    persistence_margin_j, e reutilizada em todos os pontos, ver a nota de
    cabecalho do modulo.
    """
    sc = xf._scenario_constants(scenario_params)
    envelope = _aircraft_envelope(aircraft_params, aircraft_name=aircraft_name)
    v_loiter = sc["speed_v_loiter"]

    if dash_speeds is None:
        dash_speeds = np.linspace(v_loiter, 0.98 * envelope["v_max"], num_points)

    if persistence_margin_j is None:
        persistence_margin_j = battery_sizing._daily_persistence_margin_j(
            aircraft_params, scenario_params, aircraft_name=aircraft_name
        )

    rows = []
    for dash_speed in dash_speeds:
        dash_speed = float(np.clip(dash_speed, v_loiter, envelope["v_max"]))
        rows.append(
            response_time_breakdown(
                aircraft_params,
                scenario_params,
                dash_speed,
                aircraft_name=aircraft_name,
                persistence_margin_j=persistence_margin_j,
            )
        )
    return rows


def response_time_vs_radius(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    dash_speed: float | None = None,
    radii_m: np.ndarray | None = None,
    num_points: int = 8,
) -> list[dict]:
    """Tempo de resposta em funcao do raio de excursao r, a uma velocidade de dash fixa.

    Por omissao a velocidade de dash e a fracao nominal de v_max do
    cenario, response.dash_speed_fraction, e o raio varre de 0.2 a 1.5
    vezes o raio do cenario. Cada ponto reconstroi o cenario com o novo
    excursion.radius_r, tal como battery_sizing faz com a capacidade da
    bateria.
    """
    sc = xf._scenario_constants(scenario_params)
    rc = _response_scenario_constants(scenario_params)
    envelope = _aircraft_envelope(aircraft_params, aircraft_name=aircraft_name)

    if dash_speed is None:
        dash_speed = rc["dash_speed_fraction"] * envelope["v_max"]
    dash_speed = float(np.clip(dash_speed, sc["speed_v_loiter"], envelope["v_max"]))

    r_nominal = sc["radius_r"]
    if radii_m is None:
        radii_m = np.linspace(0.2 * r_nominal, 1.5 * r_nominal, num_points)

    command_latency_s = rc["command_latency_s"]
    ac = xf._aircraft_constants(aircraft_params, aircraft_name=aircraft_name)

    rows = []
    for r in radii_m:
        r = float(r)
        scenario_variant = copy.deepcopy(scenario_params)
        scenario_variant["excursion"]["radius_r"]["value"] = r

        sc_variant = xf._scenario_constants(scenario_variant)
        profile = dash_control_profile(ac, sc_variant, dash_speed)
        result = excursion_forward_simulate(aircraft_params, scenario_variant, profile, aircraft_name)

        t_transit = transit_time_s(result, r)
        x = np.asarray(result["x"], dtype=float)
        h = np.asarray(result["h"], dtype=float)
        response_time_s = command_latency_s + t_transit
        rows.append(
            {
                "radius_r_m": r,
                "dash_speed_m_s": dash_speed,
                "command_latency_s": float(command_latency_s),
                "transit_time_s": float(t_transit),
                "response_time_s": float(response_time_s),
                "response_time_min": float(response_time_s / 60.0),
                "altitude_at_arrival_m": float(np.interp(r, x, h)),
            }
        )
    return rows


def _write_outputs(
    speed_rows: list[dict],
    radius_rows: list[dict],
    headline: dict,
    run_dir: Path,
    aircraft_name: str,
    scenario_name: str,
    nominal_dash_speed_m_s: float,
) -> None:
    """Escreve as duas tabelas, o grafico do compromisso, e o resumo com o numero de topo.

    headline e o dicionario de response_time_breakdown ao raio e a
    velocidade de dash nominais do cenario, o numero de topo do Bloco D,
    calculado exatamente e nao interpolado da grelha do varrimento de raio.
    """
    import csv
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(run_dir / "tempo_resposta_vs_velocidade.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(speed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(speed_rows)

    with open(run_dir / "tempo_resposta_vs_raio.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(radius_rows[0].keys()))
        writer.writeheader()
        writer.writerows(radius_rows)

    dash_speed = [r["dash_speed_m_s"] for r in speed_rows]
    response_min = [r["response_time_min"] for r in speed_rows]
    night_capacity = [r["night_excursion_capacity"] for r in speed_rows]
    radii_km = [r["radius_r_m"] / 1000.0 for r in radius_rows]
    response_min_r = [r["response_time_min"] for r in radius_rows]

    fig, (ax_speed, ax_radius) = plt.subplots(2, 1, figsize=(9, 8))

    ax_speed.plot(dash_speed, response_min, marker="o", color="tab:blue", label="Tempo de resposta [min]")
    ax_speed.set_xlabel("Velocidade de dash [m/s]")
    ax_speed.set_ylabel("Tempo de resposta [min]", color="tab:blue")
    ax_speed.tick_params(axis="y", labelcolor="tab:blue")
    ax_speed.grid(True)
    ax_speed.set_title(f"Compromisso do tempo de resposta, {aircraft_name}, cenario {scenario_name}")

    ax_night = ax_speed.twinx()
    ax_night.plot(dash_speed, night_capacity, marker="s", color="tab:orange", label="Excursoes noturnas [numero]")
    ax_night.set_ylabel("Capacidade de excursoes noturnas [numero]", color="tab:orange")
    ax_night.tick_params(axis="y", labelcolor="tab:orange")

    ax_radius.plot(radii_km, response_min_r, marker="o", color="tab:green")
    ax_radius.set_xlabel("Raio de excursao r [km]")
    ax_radius.set_ylabel("Tempo de resposta [min]")
    ax_radius.grid(True)
    ax_radius.set_title("Tempo de resposta em funcao do raio, a velocidade de dash nominal")

    fig.tight_layout()
    fig.savefig(run_dir / "tempo_resposta.png", dpi=150)
    plt.close(fig)

    # A capacidade de excursoes noturnas ja vem calculada em headline, que
    # e uma linha completa de response_time_breakdown a velocidade de dash
    # nominal; nominal_speed_row so serve para os campos identicos entre as
    # duas, mantido por clareza de leitura do resumo.
    nominal_speed_row = headline

    summary = {
        "aircraft": aircraft_name,
        "scenario": scenario_name,
        "note": (
            "Tempo de resposta T(r) = t_comando + t_transito(r), para um drone em loiter no "
            "centro de uma zona alertado para um alvo a distancia de solo r. t_comando e a "
            "latencia de radio do cenario, response.command_latency_s, uma ESTIMATIVA. "
            "t_transito e o instante em que a distancia percorrida atinge r numa excursao "
            "voada com o troco de saida a velocidade de dash, ver a nota de cabecalho de "
            "src/sim/response_time.py. O empilhamento de M zonas e a sintese do numero de "
            "drones ficam para o Bloco C e para a sintese de topo."
        ),
        "command_latency_s": nominal_speed_row["command_latency_s"],
        "nominal_dash_speed_m_s": nominal_dash_speed_m_s,
        "nominal_dash_speed_effective_m_s": headline["speed_at_arrival_m_s"],
        "nominal_dash_power_saturated": headline["dash_power_saturated"],
        "power_saturation_note": (
            "A velocidade de dash nominal esta acima da que a potencia maxima da aeronave "
            "consegue sustentar em voo nivelado, por isso o dash e limitado pela potencia: o "
            "drone voa a potencia maxima e a nominal_dash_speed_effective_m_s, mais baixa. "
            "Aumentar response.dash_speed_fraction acima disto nao encurta mais o tempo de "
            "resposta, ver o patamar no fim do varrimento de velocidade."
            if headline["dash_power_saturated"]
            else "A velocidade de dash nominal e sustentavel dentro da potencia maxima da aeronave."
        ),
        "scenario_radius_r_m": headline["radius_r_m"],
        "headline_response_time_s": headline["response_time_s"],
        "headline_response_time_min": headline["response_time_min"],
        "headline_transit_time_s": headline["transit_time_s"],
        "headline_altitude_at_arrival_m": headline["altitude_at_arrival_m"],
        "daily_persistence_margin_j": nominal_speed_row["daily_persistence_margin_j"],
        "night_excursion_capacity_at_nominal_dash": nominal_speed_row["night_excursion_capacity"],
        "availability_note": (
            "De dia o balanco solar cobre o consumo e o numero de excursoes fica limitado "
            "apenas pelo ciclo de servico, nao pela energia. De noite cada excursao come a "
            "margem de persistencia diaria: night_excursion_capacity_at_nominal_dash e "
            "quantas excursoes completas essa margem cobre a velocidade de dash nominal, "
            "zero se a aeronave nem sequer atravessa a noite neste cenario."
        ),
        "speed_sweep": speed_rows,
        "radius_sweep": radius_rows,
    }
    with open(run_dir / "resumo_resposta.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(
        f"Tempo de resposta ao raio do cenario ({headline['radius_r_m']:.0f} m), "
        f"velocidade de dash nominal {nominal_dash_speed_m_s:.1f} m/s: "
        f"{headline['response_time_min']:.1f} min "
        f"(t_comando {nominal_speed_row['command_latency_s']:.0f} s + t_transito {headline['transit_time_s']:.0f} s)"
    )
    print(
        f"Capacidade de excursoes noturnas a essa velocidade: "
        f"{nominal_speed_row['night_excursion_capacity']} "
        f"(margem de persistencia diaria {nominal_speed_row['daily_persistence_margin_j']:.0f} J)"
    )


def main(argv=None) -> Path:
    """Ponto de entrada de linha de comando: corre o estudo de tempo de resposta e guarda os resultados.

    Exemplo, a partir da raiz do repositorio:

        python -m src.sim.response_time --aircraft atlantiksolar --scenario excursao_base
    """
    import argparse

    from src.run import RESULTS_DIR, _aircraft_path, _scenario_path

    parser = argparse.ArgumentParser(description="Bloco D, estudo de tempo de resposta")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument("--num-points", type=int, default=8, help="numero de pontos em cada varrimento")
    args = parser.parse_args(argv)

    aircraft_path = _aircraft_path(args.aircraft)
    scenario_path = _scenario_path(args.scenario)
    aircraft_params = params.load_aircraft_params(aircraft_path)
    scenario_params = params.load_scenario_params(scenario_path)
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    sc = xf._scenario_constants(scenario_params)
    rc = _response_scenario_constants(scenario_params)
    envelope = _aircraft_envelope(aircraft_params, aircraft_name=aircraft_name)
    nominal_dash_speed = float(
        np.clip(rc["dash_speed_fraction"] * envelope["v_max"], sc["speed_v_loiter"], envelope["v_max"])
    )

    # Margem de persistencia diaria: nao depende da velocidade de dash,
    # calcula-se uma vez e passa-se a todos os consumidores, ver a nota de
    # cabecalho do modulo.
    persistence_margin_j = battery_sizing._daily_persistence_margin_j(
        aircraft_params, scenario_params, aircraft_name=aircraft_name
    )

    speed_rows = response_time_speed_sweep(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        num_points=args.num_points,
        persistence_margin_j=persistence_margin_j,
    )
    radius_rows = response_time_vs_radius(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        dash_speed=nominal_dash_speed,
        num_points=args.num_points,
    )
    headline = response_time_breakdown(
        aircraft_params,
        scenario_params,
        nominal_dash_speed,
        aircraft_name=aircraft_name,
        persistence_margin_j=persistence_margin_j,
    )

    aircraft_tag = Path(args.aircraft).stem
    scenario_tag = Path(args.scenario).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_tempo_resposta"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(
        speed_rows,
        radius_rows,
        headline,
        run_dir,
        aircraft_name,
        args.scenario,
        nominal_dash_speed_m_s=nominal_dash_speed,
    )
    return run_dir


if __name__ == "__main__":
    main()

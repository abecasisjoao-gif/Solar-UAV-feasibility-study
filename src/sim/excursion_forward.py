"""Simulacao da excursao em plano vertical por integracao para a frente.

Distinta da otimizacao por colocacao direta da Fase um,
src/phases/phase1_excursion.py: aqui os estados sao propagados a partir
de uma condicao inicial por um problema de valor inicial verdadeiro,
scipy.integrate.solve_ivp, com os controlos, coeficiente de sustentacao
e potencia eletrica, prescritos ao longo da trajetoria em vez de
otimizados. Simula a resposta a um perfil de controlo dado e nao
procura o perfil otimo, ver docs/formulacao_excursao.md para a
formulacao completa das equacoes de estado, partilhadas com a Fase um.

O lado direito das equacoes, excursion_rhs abaixo, e Python puro, sem
OpenMDAO nem Dymos, mas usa exatamente as mesmas formulas de
aerodinamica e propulsao de src/physics/aero.py e
src/physics/propulsion.py, e a mesma dinamica de ponto-massa em plano
vertical de src/ode/excursion_ode.py:

x_dot = v cos(gamma)
h_dot = v sin(gamma)
v_dot = (T - D) / m - g sin(gamma)
gamma_dot = (L - m g cos(gamma)) / (m v)
E_dot = -P

com L = 0.5 rho v^2 S C_L, D = 0.5 rho v^2 S C_D, C_D = C_D0 + k C_L^2,
T = eta_p P / v. Sem termo solar durante a excursao, tal como na Fase
um, ver a formulacao completa em docs/formulacao_excursao.md.

Perfil de controlo por omissao, prescrito em funcao da distancia
percorrida x, nao do tempo: cruzeiro de saida nivelado, planeio de
descida ate a altura de observacao com o motor desligado, e subida de
regresso ao loiter com potencia elevada, ver default_control_profile.

Como verificacao de consistencia, simulate_from_phase1_solution integra
as equacoes de estado com os controlos ja otimizados pela Fase um,
lidos da solucao de colocacao convergida, e a trajetoria resultante
tem de bater com essa mesma solucao dentro de tolerancia: se baterem,
a dinamica esta validada por um metodo independente, ver
tests/test_excursion_forward.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from src.io import params

GRAVITY = 9.80665

# Indices do vetor de estado y = [x, h, v, gamma, E], ver a nota de
# cabecalho do modulo e a formulacao em docs/formulacao_excursao.md.
IDX_X, IDX_H, IDX_V, IDX_GAMMA, IDX_E = range(5)

ControlFn = Callable[[float, np.ndarray], tuple]


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Extrai as constantes fisicas da aeronave necessarias a integracao da excursao."""

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    return {
        "mass": rv("mass.total_mass"),
        "wing_area": rv("geometry.wing_area"),
        "cd0": rv("aerodynamics.cd0"),
        "induced_drag_factor_k": rv("aerodynamics.induced_drag_factor_k"),
        "air_density": rv("aerodynamics.air_density_reference"),
        "propulsive_efficiency": rv("propulsion.propulsive_efficiency_eta_p"),
        "power_max": rv("propulsion.power_max"),
        "cl_min": rv("aerodynamics.cl_min"),
        "cl_max": rv("aerodynamics.cl_max"),
        "initial_energy_e0": rv("battery.initial_energy_e0"),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    """Extrai os parametros de cenario necessarios a integracao da excursao."""

    def rv(path):
        value, _ = params.require_value(scenario_params, path)
        return value

    return {
        "radius_r": rv("excursion.radius_r"),
        "observation_altitude_h_obs": rv("excursion.observation_altitude_h_obs"),
        "altitude_h_loiter": rv("loiter.altitude_h_loiter"),
        "speed_v_loiter": rv("loiter.speed_v_loiter"),
    }


def excursion_rhs(t: float, y: np.ndarray, control_fn: ControlFn, ac: dict) -> np.ndarray:
    """Lado direito, Python puro, das equacoes de estado da excursao em plano vertical.

    Mesma dinamica e mesmas formulas de aerodinamica e propulsao do ODE
    da Fase um, src/ode/excursion_ode.py, ver a nota de cabecalho do
    modulo. control_fn(t, y) devolve o par (CL, P) prescrito nesse
    instante e nesse estado, clipado ao envelope fisico da aeronave
    antes de entrar nas formulas, tal como os limites de caixa dos
    controlos da Fase um.
    """
    x, h, v, gamma, e = y
    CL, P = control_fn(t, y)
    CL = float(np.clip(CL, ac["cl_min"], ac["cl_max"]))
    P = float(np.clip(P, 0.0, ac["power_max"]))

    rho = ac["air_density"]
    S = ac["wing_area"]
    cd0 = ac["cd0"]
    k = ac["induced_drag_factor_k"]
    eta_p = ac["propulsive_efficiency"]
    m = ac["mass"]
    g = GRAVITY

    CD = cd0 + k * CL**2
    L = 0.5 * rho * v**2 * S * CL
    D = 0.5 * rho * v**2 * S * CD
    T = eta_p * P / v

    x_dot = v * np.cos(gamma)
    h_dot = v * np.sin(gamma)
    v_dot = (T - D) / m - g * np.sin(gamma)
    gamma_dot = (L - m * g * np.cos(gamma)) / (m * v)
    e_dot = -P

    return np.array([x_dot, h_dot, v_dot, gamma_dot, e_dot])


def _forces_along_trajectory(t_array: np.ndarray, y_array: np.ndarray, control_fn: ControlFn, ac: dict) -> dict:
    """Recalcula CL, P, L, D, T, CD em cada instante da trajetoria ja integrada, para tracado.

    solve_ivp devolve apenas os estados, os controlos e as forcas nao
    fazem parte do vetor de estado, por isso recalculam-se aqui a
    posteriori, com as mesmas formulas de excursion_rhs.
    """
    n = t_array.shape[0]
    CL = np.empty(n)
    P = np.empty(n)
    for i in range(n):
        cl_i, p_i = control_fn(t_array[i], y_array[:, i])
        CL[i] = np.clip(cl_i, ac["cl_min"], ac["cl_max"])
        P[i] = np.clip(p_i, 0.0, ac["power_max"])

    rho = ac["air_density"]
    S = ac["wing_area"]
    cd0 = ac["cd0"]
    k = ac["induced_drag_factor_k"]
    eta_p = ac["propulsive_efficiency"]

    v = y_array[IDX_V, :]
    CD = cd0 + k * CL**2
    L = 0.5 * rho * v**2 * S * CL
    D = 0.5 * rho * v**2 * S * CD
    T = eta_p * P / v

    return {"CL": CL, "P": P, "L": L, "D": D, "T": T, "CD": CD}


def _level_flight_trim_cl(ac: dict, v_ref: float) -> float:
    """CL de equilibrio de voo nivelado a velocidade v_ref, sustentacao igual ao peso."""
    cl = 2.0 * ac["mass"] * GRAVITY / (ac["air_density"] * v_ref**2 * ac["wing_area"])
    return float(np.clip(cl, ac["cl_min"], ac["cl_max"]))


def _level_flight_power(ac: dict, v_ref: float, cl_trim: float) -> float:
    """Potencia eletrica de voo nivelado nao acelerado a v_ref, com o CL de equilibrio dado."""
    cd = ac["cd0"] + ac["induced_drag_factor_k"] * cl_trim**2
    d = 0.5 * ac["air_density"] * v_ref**2 * ac["wing_area"] * cd
    return float(np.clip(d * v_ref / ac["propulsive_efficiency"], 0.0, ac["power_max"]))


def default_control_profile(
    ac: dict,
    sc: dict,
    outbound_cruise_fraction: float = 0.3,
    glide_cl_factor: float = 0.82,
    climb_power_fraction: float = 0.95,
) -> ControlFn:
    """Perfil de controlo simples e fisico, prescrito em funcao da distancia percorrida x.

    Tres troços, ver a nota de cabecalho do modulo: cruzeiro de saida
    nivelado ate outbound_cruise_fraction de r, planeio de descida ate
    ao ponto de observacao, x igual a r, com o motor desligado, e
    subida de regresso ao loiter, entre x igual a r e 2r, com potencia
    elevada, ver a nota sobre x, distancia percorrida, nao posicao com
    sinal, em docs/formulacao_excursao.md.

    cl_trim e o CL de equilibrio de voo nivelado a velocidade de
    loiter. glide_cl_factor reduz esse CL no planeio, sustentacao
    abaixo do peso a essa velocidade, o que produz uma descida por
    construcao, gamma_dot negativo. climb_power_fraction fixa a
    potencia de subida como fracao da potencia eletrica maxima da
    aeronave. No troço de regresso, a potencia elevada de subida
    mantem-se so ate a altura voltar a atingir a altura de loiter,
    depois nivela-se em cruzeiro, ver control_fn abaixo: sem este
    nivelamento por realimentacao de h, uma subida a potencia constante
    ate x igual a 2r pode ultrapassar largamente a altura de loiter, se
    a taxa de subida for generosa face a distancia de regresso
    disponivel.
    """
    r = sc["radius_r"]
    v_loiter = sc["speed_v_loiter"]
    h_loiter = sc["altitude_h_loiter"]

    cl_trim = _level_flight_trim_cl(ac, v_loiter)
    p_trim = _level_flight_power(ac, v_loiter, cl_trim)
    cl_glide = float(np.clip(glide_cl_factor * cl_trim, ac["cl_min"], ac["cl_max"]))
    p_climb = float(np.clip(climb_power_fraction * ac["power_max"], 0.0, ac["power_max"]))

    x_end_cruise = outbound_cruise_fraction * r

    def control_fn(t: float, y: np.ndarray) -> tuple:
        x = y[IDX_X]
        h = y[IDX_H]
        if x < x_end_cruise:
            return cl_trim, p_trim
        if x < r:
            return cl_glide, 0.0
        if h < h_loiter:
            return cl_trim, p_climb
        return cl_trim, p_trim

    return control_fn


def _report_trajectory(solution, t_report: np.ndarray, control_fn: ControlFn, ac: dict, r: float) -> dict:
    """Amostra a solucao densa de solve_ivp em t_report e recalcula forcas e potencias."""
    y_report = solution.sol(t_report)
    forces = _forces_along_trajectory(t_report, y_report, control_fn, ac)

    x = y_report[IDX_X, :]
    distance_to_loiter = r - np.abs(x - r)

    return {
        "t": t_report,
        "x": x,
        "h": y_report[IDX_H, :],
        "v": y_report[IDX_V, :],
        "gamma": y_report[IDX_GAMMA, :],
        "E": y_report[IDX_E, :],
        "distance_to_loiter": distance_to_loiter,
        **forces,
    }


def simulate_excursion(
    aircraft_params: dict,
    scenario_params: dict,
    control_profile: ControlFn | None = None,
    aircraft_name: str = "",
    n_report: int = 400,
    max_duration_factor: float = 6.0,
) -> dict:
    """Integra a excursao para a frente a partir do loiter, com controlos prescritos.

    control_profile, se dado, e uma funcao (t, y) -> (CL, P); por
    omissao usa-se default_control_profile. A integracao termina por um
    evento quando x atinge 2r, o regresso ao loiter, ver a nota sobre x
    em docs/formulacao_excursao.md, ou ao fim de um tempo maximo de
    seguranca, max_duration_factor vezes a duracao nominal de uma ida e
    volta em linha reta a velocidade de loiter, se esse evento nunca
    ocorrer, por exemplo com um perfil de controlo fisicamente
    inconsistente que nunca fecha a excursao.

    Devolve um dicionario com as series temporais dos estados e das
    forcas e potencias recalculadas ao longo da trajetoria, em
    n_report instantes igualmente espacados entre o inicio e o fim da
    integracao.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    if control_profile is None:
        control_profile = default_control_profile(ac, sc)

    y0 = np.array([0.0, sc["altitude_h_loiter"], sc["speed_v_loiter"], 0.0, ac["initial_energy_e0"]])

    r = sc["radius_r"]
    t_nominal = 2.0 * r / sc["speed_v_loiter"]
    t_max = max_duration_factor * t_nominal

    def event_return_to_loiter(t, y, *_args):
        return y[IDX_X] - 2.0 * r

    event_return_to_loiter.terminal = True
    event_return_to_loiter.direction = 1.0

    solution = solve_ivp(
        excursion_rhs,
        t_span=(0.0, t_max),
        y0=y0,
        args=(control_profile, ac),
        method="RK45",
        max_step=t_nominal / 200.0,
        events=event_return_to_loiter,
        dense_output=True,
        rtol=1e-8,
        atol=1e-6,
    )
    if not solution.success:
        raise RuntimeError(f"Integracao da excursao falhou: {solution.message}")

    t_final = solution.t[-1]
    t_report = np.linspace(0.0, t_final, n_report)
    result = _report_trajectory(solution, t_report, control_profile, ac, r)
    result["reached_loiter"] = bool(solution.t_events[0].size > 0)
    return result


def _phase1_control_and_state(prob) -> dict:
    """Extrai controlos e trajetoria da solucao convergida da Fase um.

    Le a timeseries do problema Dymos ja resolvido, ordenada por tempo,
    para servir de perfil de controlo e de condicao inicial a
    reproducao por integracao para a frente, ver
    simulate_from_phase1_solution.
    """
    phase_path = "traj.excursion"
    t = prob.get_val(f"{phase_path}.timeseries.time", units="s").flatten()
    order = np.argsort(t)

    fields = {"CL": None, "P": "W", "x": "m", "h": "m", "v": "m/s", "gamma": "rad", "E": "J"}
    data = {"t": t[order]}
    for name, units in fields.items():
        data[name] = prob.get_val(f"{phase_path}.timeseries.{name}", units=units).flatten()[order]
    return data


def _segment_index_ranges(t: np.ndarray) -> list[tuple[int, int]]:
    """Particiona os indices da timeseries em segmentos de colocacao Radau.

    A transcricao Radau, mesmo comprimida, partilha o estado mas nao o
    controlo entre segmentos: a timeseries repete o tempo exato de cada
    fronteira de segmento, uma vez com o valor de controlo aproximado
    pelo polinomio do segmento que termina aí, outra com o valor do
    polinomio do segmento que começa aí, ver a nota de cabecalho de
    phase1_control_profile. Estes tempos repetidos, diff igual a zero,
    marcam as fronteiras entre segmentos.
    """
    dup_positions = np.where(np.diff(t) == 0.0)[0]
    starts = [0] + [i + 1 for i in dup_positions]
    ends = [i for i in dup_positions] + [len(t) - 1]
    return list(zip(starts, ends))


def _piecewise_polynomial_control(t: np.ndarray, values: np.ndarray, segment_ranges: list[tuple[int, int]]):
    """Interpolador por troços, um polinomio proprio por segmento de colocacao.

    Cada segmento Radau representa o controlo internamente por um
    polinomio proprio, de grau igual ao numero de nos do segmento menos
    um; ajustar esse mesmo polinomio aos nos de cada segmento, em vez de
    interpolar linearmente ou globalmente entre todos os nos da
    timeseries, reproduz fielmente essa representacao, incluindo a
    descontinuidade genuina do controlo entre segmentos. O tempo e
    deslocado para a origem de cada segmento antes do ajuste, para
    evitar mal condicionamento numerico do polinomio a tempos absolutos
    grandes.
    """
    segment_starts = np.array([t[s] for s, _ in segment_ranges])
    fits = []
    for s, e in segment_ranges:
        t_seg = t[s : e + 1]
        v_seg = values[s : e + 1]
        t0 = t_seg[0]
        degree = len(t_seg) - 1
        coeffs = np.polyfit(t_seg - t0, v_seg, degree) if degree > 0 else np.array([v_seg[0]])
        fits.append((t0, coeffs))

    def evaluate(t_query: float) -> float:
        idx = int(np.clip(np.searchsorted(segment_starts, t_query, side="right") - 1, 0, len(fits) - 1))
        t0, coeffs = fits[idx]
        return float(np.polyval(coeffs, t_query - t0))

    return evaluate


def phase1_control_profile(phase1_state: dict) -> ControlFn:
    """Perfil de controlo por reconstrucao polinomial por segmento da solucao convergida da Fase um.

    Funcao so do tempo, usada pela verificacao de consistencia:
    integrar para a frente com estes controlos deve reproduzir a
    trajetoria de colocacao da Fase um, dentro de tolerancia, ver a
    nota de cabecalho do modulo e _piecewise_polynomial_control.
    """
    t = phase1_state["t"]
    segment_ranges = _segment_index_ranges(t)
    cl_eval = _piecewise_polynomial_control(t, phase1_state["CL"], segment_ranges)
    p_eval = _piecewise_polynomial_control(t, phase1_state["P"], segment_ranges)

    def control_fn(t_query: float, y: np.ndarray) -> tuple:
        return cl_eval(t_query), p_eval(t_query)

    return control_fn


def simulate_from_phase1_solution(
    aircraft_params: dict,
    scenario_params: dict,
    prob,
    aircraft_name: str = "",
    n_report: int = 400,
) -> dict:
    """Integra a excursao para a frente com os controlos ja otimizados pela Fase um.

    Verificacao de consistencia: se esta trajetoria, obtida por um
    metodo de integracao independente, scipy.integrate.solve_ivp sobre
    um lado direito de Python puro, bater com a solucao de colocacao
    convergida da Fase um dentro de tolerancia, a dinamica esta
    validada por duas vias distintas, ver tests/test_excursion_forward.py.

    prob e o objeto om.Problem da Fase um ja resolvido,
    prob.run_driver() ja chamado com sucesso.

    Nota sobre o ultimo no da timeseries: os estados h, v e gamma da
    Fase um tem fix_final=True, ver src/phases/phase1_excursion.py. Na
    transcricao Radau, o valor desse ultimo no e extrapolado a partir
    dos nos de colocacao interiores, nao um ponto onde a equacao
    diferencial e imposta localmente, por isso pode corresponder a uma
    manobra final abrupta que a reproducao por integracao aberta,
    independente da malha, tem dificuldade em acompanhar exatamente,
    mesmo com os controlos reconstruidos com fidelidade, ver
    tests/test_excursion_forward.py para a verificacao correspondente,
    que compara o interior da trajetoria e a energia total consumida em
    vez do ultimo no exato.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)
    phase1_state = _phase1_control_and_state(prob)
    control_fn = phase1_control_profile(phase1_state)

    y0 = np.array([
        phase1_state["x"][0],
        phase1_state["h"][0],
        phase1_state["v"][0],
        phase1_state["gamma"][0],
        phase1_state["E"][0],
    ])
    t_final = float(phase1_state["t"][-1])

    solution = solve_ivp(
        excursion_rhs,
        t_span=(0.0, t_final),
        y0=y0,
        args=(control_fn, ac),
        method="RK45",
        max_step=t_final / 200.0,
        dense_output=True,
        rtol=1e-8,
        atol=1e-6,
    )
    if not solution.success:
        raise RuntimeError(f"Integracao a partir da solucao da Fase um falhou: {solution.message}")

    t_report = np.linspace(0.0, t_final, n_report)
    result = _report_trajectory(solution, t_report, control_fn, ac, sc["radius_r"])
    result["phase1_state"] = phase1_state
    return result


def _write_outputs(result: dict, run_dir: Path, aircraft_name: str) -> None:
    """Escreve a timeseries, a figura da trajetoria e o resumo de energia da integracao para a frente."""
    import csv
    import json

    from src.sim.visualize_excursion import plot_excursion

    fields = ["t", "x", "h", "v", "gamma", "E", "CL", "P", "L", "D", "T", "CD"]
    with open(run_dir / "timeseries_forward.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row in zip(*(result[field] for field in fields)):
            writer.writerow(row)

    plot_excursion(result, aircraft_name, run_dir / "trajetoria_forward.png")

    energy_consumed = float(result["E"][0] - result["E"][-1])
    summary = {
        "aircraft": aircraft_name,
        "duration_s": float(result["t"][-1]),
        "initial_energy_j": float(result["E"][0]),
        "final_energy_j": float(result["E"][-1]),
        "energy_consumed_j": energy_consumed,
        "reached_loiter": result.get("reached_loiter", True),
    }
    with open(run_dir / "resumo_forward.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(f"Energia eletrica consumida (integracao para a frente): {energy_consumed:.1f} J")


def main(argv=None) -> Path:
    """Ponto de entrada de linha de comando: integra a excursao para a frente e guarda os resultados.

    Exemplos, a partir da raiz do repositorio:

        python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base
        python -m src.sim.excursion_forward --aircraft atlantiksolar --scenario excursao_base --reproduce-phase1
    """
    import argparse

    from src.run import RESULTS_DIR, _aircraft_path, _scenario_path

    parser = argparse.ArgumentParser(description="Integracao para a frente da excursao em plano vertical")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument(
        "--reproduce-phase1",
        action="store_true",
        help=(
            "em vez do perfil de controlo simples por omissao, resolve a Fase um por colocacao "
            "e integra para a frente com os seus controlos otimos, verificacao de consistencia"
        ),
    )
    parser.add_argument("--num-segments", type=int, default=10, help="numero de segmentos da Fase um, se --reproduce-phase1")
    parser.add_argument("--transcription-order", type=int, default=3, help="ordem da transcricao da Fase um, se --reproduce-phase1")
    args = parser.parse_args(argv)

    aircraft_path = _aircraft_path(args.aircraft)
    scenario_path = _scenario_path(args.scenario)
    aircraft_params = params.load_aircraft_params(aircraft_path)
    scenario_params = params.load_scenario_params(scenario_path)
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    if args.reproduce_phase1:
        import openmdao.api as om

        from src.phases import phase1_excursion

        prob, phase = phase1_excursion.build_phase1_problem(
            aircraft_params,
            scenario_params,
            aircraft_name=aircraft_name,
            num_segments=args.num_segments,
            transcription_order=args.transcription_order,
        )
        prob.driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
        prob.driver.options["maxiter"] = 300
        prob.driver.options["tol"] = 1e-6
        prob.setup()
        phase1_excursion.set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name=aircraft_name)
        driver_result = prob.run_driver()
        if not driver_result.success:
            raise RuntimeError(f"Fase um nao convergiu, motivo: {driver_result.exit_status}")

        result = simulate_from_phase1_solution(aircraft_params, scenario_params, prob, aircraft_name=aircraft_name)
        suffix = "excursao_forward_phase1"
    else:
        result = simulate_excursion(aircraft_params, scenario_params, aircraft_name=aircraft_name)
        suffix = "excursao_forward"

    aircraft_tag = Path(args.aircraft).stem
    scenario_tag = Path(args.scenario).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(result, run_dir, aircraft_name)
    return run_dir


if __name__ == "__main__":
    main()

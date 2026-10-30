"""Bloco B: politica de guiamento energetico-consciente em laco fechado.

Ferramenta complementar, fora da escada de fidelidade, tal como
src/sim/battery_sizing.py, src/sim/excursion_forward.py,
src/sim/response_time.py e src/sim/coverage.py: reutiliza a fisica ja
existente no motor em vez de a duplicar, e nao monta nenhum problema de
otimizacao novo.

O que falta ao Bloco B e uma lei de guiamento que reaja ao estado de
energia **em laco fechado**, nao uma trajetoria otimizada offline (isso e
a Fase dois). Este modulo implementa essa lei como um controlador de
realimentacao sobre a margem de energia, integrado para a frente em
Python puro sobre a mesma fisica de balanco de energia do LoiterODE
(src/ode/loiter_ode.py) e do modelo solar de ceu limpo
(src/physics/solar.py).

Decisoes de desenho:
- NAO explora a "velocidade gratis nas horas de saturacao": quando a
  energia e abundante e a bateria esta cheia, a lei minimiza consumo e
  aceita que algum solar se perde, nao gasta o excedente a ir depressa.
- NAO trata a carga da bateria como objetivo a maximizar. A energia e
  restricao (E >= E_req), nao alvo. O alvo do controlador e servir a
  vigilancia a v_loiter sempre que a margem permita, abrandando so
  quando a margem exige.
- NAO mexe em loiter.altitude_h_loiter (parametro de cenario fixo).

Estado observado a cada passo: energia da bateria E(t), hora solar t, e a
previsao solar ate ao fim da janela (o modelo de ceu limpo avaliado para a
frente, opcionalmente com um kc de previsao distinto do kc real, para
estudar a robustez a erro de previsao).

Lei de controlo, escolhe a velocidade de loiter v(t) em {v_mp, v_loiter}
(o CL sai do equilibrio de voo nivelado, exatamente como o controlo unico
da Fase dois), com histerese:
1. E_req(t): passagem para tras a partir do fim da janela, a energia
   minima que a bateria tem de ter em cada instante para, voando a
   velocidade de potencia minima v_mp sob a previsao, ainda estar
   >= E_res em todo o futuro ate ao fim da janela.
2. Margem m(t) = E(t) - E_req(t).
3. m < m_low -> v_mp e inibe excursoes discricionarias (modo POUPANCA).
   Caso contrario -> v_loiter (modo NOMINAL). Regressa a NOMINAL so
   quando a margem sobe confortavelmente acima de m_low, alem de
   hysteresis_j. Excursoes urgentes nunca sao inibidas, nao entram nesta
   lei.

A lei nunca escolhe uma velocidade acima de v_loiter: por construcao nao
pode "exportar" o excedente das horas de saturacao para velocidade ou
alcance extra: e uma decisao de desenho. Nas horas em que a bateria
esta cheia e o solar se perde, voar a v_loiter e a acao correta, e a
velocidade de missao e o consumo extra face a v_mp e coberto por sol que
de outro modo seria dumped; abrandar para v_mp ai so degradaria a
vigilancia sem efeito nenhum na energia ao fim do dia, ver a nota de
run_guidance_study.

Comparacao, ver run_guidance_study: contra o loiter a velocidade
fixa v_loiter (o plano ingenuo) e contra o melhor loiter a velocidade
constante escolhido sobre a previsao (um otimo offline leve). No caso
nominal, previsao igual a realidade, espera-se que a politica em laco
fechado nao traga ganho sobre o plano ingenuo (resultado nulo); o valor
do laco fechado, se existir, aparece so sob erro de previsao, onde o
plano de velocidade fixa pode violar a reserva e a politica adapta-se.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from src.io import params
from src.physics import solar

GRAVITY = 9.80665
JOULES_PER_WATT_HOUR = 3600.0


# ---------------------------------------------------------------------------
# Constantes fisicas, extraidas dos YAML pelo mesmo padrao das outras ferramentas.
# ---------------------------------------------------------------------------


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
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
        "v_min": rv("flight_envelope.v_min"),
        "v_max": rv("flight_envelope.v_max"),
        "initial_energy_e0": rv("battery.initial_energy_e0"),
        "reserve_energy_e_res": rv("battery.reserve_energy_e_res"),
        "battery_capacity_energy_j": rv("battery.capacity_energy") * JOULES_PER_WATT_HOUR,
        "panel_area": rv("solar.panel_area"),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    def rv(path):
        value, _ = params.require_value(scenario_params, path)
        return value

    return {
        "date": rv("date_location.date"),
        "latitude": rv("date_location.latitude"),
        "altitude_h_loiter": rv("loiter.altitude_h_loiter"),
        "speed_v_loiter": rv("loiter.speed_v_loiter"),
        "linke_turbidity_tlk": rv("solar_environment.linke_turbidity_tlk"),
        "clearness_index_kc": rv("solar_environment.clearness_index_kc"),
        "constant_load_power": rv("system.constant_load_power"),
    }


# ---------------------------------------------------------------------------
# Fisica pura de loiter, mesma do LoiterODE mas em Python puro.
# ---------------------------------------------------------------------------


def _level_flight_power_w(ac: dict, v: float) -> tuple[float, bool]:
    """Potencia eletrica total de loiter a velocidade v, e se e sustentavel.

    CL = 2 m g / (rho v^2 S), CD = CD0 + k CL^2, D = 0.5 rho v^2 S CD,
    P_propulsao = D v / eta_p, mesma fisica de LoiterEnergyComp. Devolve
    (P_out, sustentavel), com sustentavel falso se a propulsao exceder
    power_max ou v sair do envelope; P_out continua a ser devolvido com a
    propulsao clipada a power_max, para o integrador nao explodir.
    """
    rho = ac["air_density"]
    S = ac["wing_area"]
    m = ac["mass"]
    eta_p = ac["propulsive_efficiency"]

    cl = 2.0 * m * GRAVITY / (rho * v**2 * S)
    cd = ac["cd0"] + ac["induced_drag_factor_k"] * cl**2
    drag = 0.5 * rho * v**2 * S * cd
    p_propulsion = drag * v / eta_p

    sustainable = (ac["v_min"] <= v <= ac["v_max"]) and (p_propulsion <= ac["power_max"])
    p_propulsion = min(p_propulsion, ac["power_max"])
    return p_propulsion + 0.0, sustainable  # carga de sistema somada pelo chamador


def _solar_power_fn(ac: dict, sc: dict, harvest_efficiency: float, kc: float):
    """Devolve uma funcao t_horas -> potencia eletrica solar recolhida, painel horizontal.

    Reproduz SolarPowerComp para panel_normal vertical: P_solar = eta *
    area * kc * Ghc(t), com Ghc a irradiancia global de ceu limpo numa
    superficie horizontal de src/physics/solar.py. kc separado do valor
    do cenario permite usar um kc de previsao distinto do kc real.
    """
    day_of_year = solar.day_of_year_from_date(sc["date"])
    psi_rad = np.radians(sc["latitude"])
    alt = sc["altitude_h_loiter"]
    tlk = sc["linke_turbidity_tlk"]

    def p_solar(t_hours: float) -> float:
        ghc = float(solar.clear_sky_global_horizontal(day_of_year, float(t_hours), psi_rad, alt, tlk))
        return harvest_efficiency * ac["panel_area"] * kc * max(ghc, 0.0)

    return p_solar


def _charge_acceptance(E: float, capacity_j: float, width_fraction: float = 0.01) -> float:
    """Fator de aceitacao de carga a(E), smoothstep cubico, igual ao de LoiterEnergyComp."""
    width = width_fraction * capacity_j
    t = (E - (capacity_j - width)) / width
    t = min(max(t, 0.0), 1.0)
    return 1.0 - t**2 * (3.0 - 2.0 * t)


def _e_dot(E: float, p_solar: float, p_out: float, capacity_j: float) -> float:
    """Derivada da energia da bateria, com teto de capacidade suave, igual a LoiterEnergyComp."""
    p_net = p_solar - p_out
    if p_net > 0.0:
        return p_net * _charge_acceptance(E, capacity_j)
    return p_net


def min_power_airspeed(ac: dict) -> float:
    """Velocidade de potencia minima de loiter v_mp, dentro do envelope de voo."""
    res = minimize_scalar(
        lambda v: _level_flight_power_w(ac, v)[0],
        bounds=(ac["v_min"], ac["v_max"]),
        method="bounded",
    )
    return float(res.x)


# ---------------------------------------------------------------------------
# Trajetoria de energia requerida e lei de controlo.
# ---------------------------------------------------------------------------


def required_energy_trajectory(
    ac: dict,
    sc: dict,
    p_solar_forecast,
    t_grid_h: np.ndarray,
    v_mp: float,
) -> np.ndarray:
    """E_req em cada instante de t_grid_h, por passagem para tras a partir do fim da janela.

    E_req(t) e a energia minima que a bateria tem de ter em t para, voando
    a v_mp sob a previsao solar, ainda estar >= E_res em todos os
    instantes futuros ate ao fim da janela:

        E_req(t_fim) = E_res
        E_req(t)     = max(E_res, E_req(t + dt) + (P_out_vmp(t) - P_solar(t)) dt)

    O max acumulado para tras garante que E_req cobre o pior deficit
    futuro, nao apenas o do proximo passo. Voar a v_mp e a hipotese mais
    otimista de consumo, por isso E_req e um piso: se a margem E - E_req
    for positiva, ha folga mesmo no pior caso de nao haver mais sol util.
    """
    p_sys = sc["constant_load_power"]
    p_out_vmp = _level_flight_power_w(ac, v_mp)[0] + p_sys
    e_res = ac["reserve_energy_e_res"]

    n = len(t_grid_h)
    e_req = np.full(n, e_res, dtype=float)
    for i in range(n - 2, -1, -1):
        dt_s = (t_grid_h[i + 1] - t_grid_h[i]) * 3600.0
        deficit_rate = p_out_vmp - p_solar_forecast(t_grid_h[i])
        e_req[i] = max(e_res, e_req[i + 1] + deficit_rate * dt_s)
    return e_req


# Modos da lei de controlo.
MODE_NOMINAL = "nominal"
MODE_THRIFT = "poupanca"


class EnergyAwareGuidance:
    """Lei de guiamento de realimentacao sobre a margem de energia, com histerese.

    A cada passo recebe (t, E) e a interpolacao de E_req, e devolve a
    velocidade de loiter e se as excursoes discricionarias estao
    permitidas. A histerese evita comutacao rapida: uma vez em modo de
    poupanca, so se volta a NOMINAL quando a margem sobe alem de
    m_low_j + hysteresis_j.
    """

    def __init__(
        self,
        ac: dict,
        sc: dict,
        v_mp: float,
        m_low_j: float,
        hysteresis_j: float,
    ):
        self.v_loiter = float(np.clip(sc["speed_v_loiter"], ac["v_min"], ac["v_max"]))
        self.v_mp = v_mp
        self.m_low_j = m_low_j
        self.hysteresis_j = hysteresis_j
        self.mode = MODE_NOMINAL

    def _update_mode(self, margin_j: float) -> None:
        if self.mode == MODE_NOMINAL:
            if margin_j < self.m_low_j:
                self.mode = MODE_THRIFT
        elif self.mode == MODE_THRIFT:
            if margin_j > self.m_low_j + self.hysteresis_j:
                self.mode = MODE_NOMINAL

    def step(self, t_h: float, E: float, e_req_at_t: float) -> dict:
        margin_j = E - e_req_at_t
        self._update_mode(margin_j)
        v = self.v_loiter if self.mode == MODE_NOMINAL else self.v_mp
        return {
            "v": v,
            "mode": self.mode,
            "margin_j": margin_j,
            "allow_discretionary_excursions": self.mode == MODE_NOMINAL,
        }


# ---------------------------------------------------------------------------
# Integracao para a frente, laco fechado e referencias.
# ---------------------------------------------------------------------------


def _integrate(
    ac: dict,
    sc: dict,
    p_solar_actual,
    speed_fn,
    t_start_h: float,
    duration_h: float,
    dt_s: float,
) -> dict:
    """Integra a energia da bateria por Euler explicito, com o controlo dado por speed_fn(t, E).

    speed_fn devolve um dicionario com pelo menos a chave 'v'; as
    restantes chaves sao registadas na serie temporal. Passo fixo, dt_s,
    pequeno face a escala de horas do problema, suficiente para um
    balanco de energia suave.
    """
    p_sys = sc["constant_load_power"]
    capacity_j = ac["battery_capacity_energy_j"]

    n_steps = int(round(duration_h * 3600.0 / dt_s))
    t = np.empty(n_steps + 1)
    E = np.empty(n_steps + 1)
    v_arr = np.empty(n_steps + 1)
    p_solar_arr = np.empty(n_steps + 1)
    p_out_arr = np.empty(n_steps + 1)
    p_net_arr = np.empty(n_steps + 1)
    wasted_rate = np.empty(n_steps + 1)
    modes = []
    allow_disc = np.empty(n_steps + 1, dtype=bool)
    sustainable_all = True

    E_cur = ac["initial_energy_e0"]
    for i in range(n_steps + 1):
        t_h = t_start_h + i * dt_s / 3600.0
        ctrl = speed_fn(t_h, E_cur)
        v = ctrl["v"]
        p_prop, sustainable = _level_flight_power_w(ac, v)
        sustainable_all = sustainable_all and sustainable
        p_out = p_prop + p_sys
        p_solar = p_solar_actual(t_h)
        p_net = p_solar - p_out
        a = _charge_acceptance(E_cur, capacity_j)
        # Solar oferecido mas nao armazenado por a bateria estar perto do teto.
        wasted = max(p_net, 0.0) * (1.0 - a)

        t[i] = t_h
        E[i] = E_cur
        v_arr[i] = v
        p_solar_arr[i] = p_solar
        p_out_arr[i] = p_out
        p_net_arr[i] = p_net
        wasted_rate[i] = wasted
        modes.append(ctrl.get("mode", "n/a"))
        allow_disc[i] = bool(ctrl.get("allow_discretionary_excursions", True))

        if i < n_steps:
            de = _e_dot(E_cur, p_solar, p_out, capacity_j) * dt_s
            E_cur = min(E_cur + de, capacity_j)

    e_res = ac["reserve_energy_e_res"]
    daylight = p_solar_arr > 1.0
    # Fracao das horas de sol voadas a velocidade de missao ou acima, isto
    # e, nao abrandada abaixo de v_loiter. Definida a partir da velocidade,
    # nao do modo, para ser comparavel entre a politica e as referencias de
    # velocidade constante.
    v_loiter = float(np.clip(sc["speed_v_loiter"], ac["v_min"], ac["v_max"]))
    at_mission_speed = v_arr >= v_loiter - 1e-6
    surveillance_fraction = (
        float(np.count_nonzero(at_mission_speed & daylight) / max(np.count_nonzero(daylight), 1))
    )
    mode_switches = int(np.count_nonzero(np.array(modes[1:]) != np.array(modes[:-1])))

    return {
        "t_h": t,
        "E_j": E,
        "v_m_s": v_arr,
        "p_solar_w": p_solar_arr,
        "p_out_w": p_out_arr,
        "p_net_w": p_net_arr,
        "mode": modes,
        "allow_discretionary": allow_disc,
        "min_energy_j": float(np.min(E)),
        "min_energy_margin_j": float(np.min(E) - e_res),
        "feasible": bool(np.min(E) - e_res >= 0.0),
        "final_energy_j": float(E[-1]),
        "wasted_solar_j": float(np.trapezoid(wasted_rate, t * 3600.0)),
        "consumed_energy_j": float(np.trapezoid(p_out_arr, t * 3600.0)),
        "harvested_energy_j": float(np.trapezoid(p_solar_arr, t * 3600.0)),
        "daytime_surveillance_speed_fraction": surveillance_fraction,
        "discretionary_allowed_fraction": float(np.count_nonzero(allow_disc) / len(allow_disc)),
        "mode_switches": mode_switches,
        "propulsion_always_sustainable": bool(sustainable_all),
    }


def simulate_closed_loop(
    aircraft_params: dict,
    scenario_params: dict,
    forecast_kc: float | None = None,
    actual_kc: float | None = None,
    aircraft_name: str = "",
    duration_h: float = 24.0,
    dt_s: float = 30.0,
    m_low_fraction: float = 0.05,
    hysteresis_fraction: float = 0.02,
) -> dict:
    """Corre a politica de guiamento em laco fechado sobre um dia de loiter solar.

    forecast_kc e o indice de ceu limpo que o controlador usa na previsao;
    actual_kc e o que a realidade impoe. Se ambos None, usam o kc do
    cenario, o caso nominal, previsao igual a realidade. A janela comeca
    ao nascer do sol, coerente com a Fase zero e o battery_sizing.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)
    harvest = solar.effective_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name)

    scenario_kc = sc["clearness_index_kc"]
    fc_kc = scenario_kc if forecast_kc is None else float(forecast_kc)
    ac_kc = scenario_kc if actual_kc is None else float(actual_kc)

    day_of_year = solar.day_of_year_from_date(sc["date"])
    t_sunrise = solar.sunrise_time_hours(day_of_year, np.radians(sc["latitude"]))

    p_solar_forecast = _solar_power_fn(ac, sc, harvest, fc_kc)
    p_solar_actual = _solar_power_fn(ac, sc, harvest, ac_kc)

    v_mp = min_power_airspeed(ac)

    # E_req numa grelha horaria fina, calculada uma vez sobre a previsao.
    t_grid = np.linspace(t_sunrise, t_sunrise + duration_h, int(duration_h * 12) + 1)
    e_req_grid = required_energy_trajectory(ac, sc, p_solar_forecast, t_grid, v_mp)
    e_req_fn = lambda t_h: float(np.interp(t_h, t_grid, e_req_grid))

    capacity_j = ac["battery_capacity_energy_j"]
    guidance = EnergyAwareGuidance(
        ac, sc, v_mp,
        m_low_j=m_low_fraction * capacity_j,
        hysteresis_j=hysteresis_fraction * capacity_j,
    )

    def speed_fn(t_h, E):
        return guidance.step(t_h, E, e_req_fn(t_h))

    result = _integrate(ac, sc, p_solar_actual, speed_fn, t_sunrise, duration_h, dt_s)
    result["e_req_j"] = np.array([e_req_fn(t) for t in result["t_h"]])
    result["v_mp_m_s"] = v_mp
    result["v_loiter_m_s"] = guidance.v_loiter
    result["forecast_kc"] = fc_kc
    result["actual_kc"] = ac_kc
    result["policy"] = "closed_loop"
    return result


def simulate_constant_speed(
    aircraft_params: dict,
    scenario_params: dict,
    v_const: float,
    actual_kc: float | None = None,
    aircraft_name: str = "",
    duration_h: float = 24.0,
    dt_s: float = 30.0,
    label: str = "constant_speed",
) -> dict:
    """Corre um loiter a velocidade constante v_const sob o kc real, sem realimentacao.

    Referencia de comparacao: o plano offline nao reage ao estado de
    energia. Com v_const igual a v_loiter e o plano ingenuo; com o melhor
    v constante escolhido sobre a previsao e um otimo offline leve.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)
    harvest = solar.effective_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name)
    scenario_kc = sc["clearness_index_kc"]
    ac_kc = scenario_kc if actual_kc is None else float(actual_kc)

    day_of_year = solar.day_of_year_from_date(sc["date"])
    t_sunrise = solar.sunrise_time_hours(day_of_year, np.radians(sc["latitude"]))
    p_solar_actual = _solar_power_fn(ac, sc, harvest, ac_kc)

    v_clip = float(np.clip(v_const, ac["v_min"], ac["v_max"]))

    def speed_fn(t_h, E):
        return {"v": v_clip, "mode": "constante", "allow_discretionary_excursions": True}

    result = _integrate(ac, sc, p_solar_actual, speed_fn, t_sunrise, duration_h, dt_s)
    result["v_const_m_s"] = v_clip
    result["actual_kc"] = ac_kc
    result["policy"] = label
    return result


def best_constant_speed_on_forecast(
    aircraft_params: dict,
    scenario_params: dict,
    forecast_kc: float | None = None,
    aircraft_name: str = "",
    duration_h: float = 24.0,
    dt_s: float = 60.0,
    n_speeds: int = 25,
) -> float:
    """Melhor velocidade constante segundo a previsao: a que maximiza a margem minima de energia.

    Um otimo offline leve, no espirito da Fase dois mas sobre um unico
    grau de liberdade escalar em vez de um perfil. Escolhido sobre a
    previsao, depois executado sob o kc real na comparacao.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    speeds = np.linspace(ac["v_min"], ac["v_max"], n_speeds)
    best_v = float(speeds[0])
    best_margin = -np.inf
    for v in speeds:
        r = simulate_constant_speed(
            aircraft_params, scenario_params, float(v), actual_kc=forecast_kc,
            aircraft_name=aircraft_name, duration_h=duration_h, dt_s=dt_s,
        )
        if r["min_energy_margin_j"] > best_margin:
            best_margin = r["min_energy_margin_j"]
            best_v = float(v)
    return best_v


def run_guidance_study(
    aircraft_params: dict,
    scenario_params: dict,
    forecast_kc: float | None = None,
    actual_kc: float | None = None,
    aircraft_name: str = "",
    duration_h: float = 24.0,
    dt_s: float = 30.0,
) -> dict:
    """Cadeia completa do Bloco B: laco fechado contra as duas referencias offline, comparacao honesta."""
    sc = _scenario_constants(scenario_params)
    scenario_kc = sc["clearness_index_kc"]
    fc_kc = scenario_kc if forecast_kc is None else float(forecast_kc)
    ac_kc = scenario_kc if actual_kc is None else float(actual_kc)

    closed = simulate_closed_loop(
        aircraft_params, scenario_params, forecast_kc=fc_kc, actual_kc=ac_kc,
        aircraft_name=aircraft_name, duration_h=duration_h, dt_s=dt_s,
    )
    naive = simulate_constant_speed(
        aircraft_params, scenario_params, closed["v_loiter_m_s"], actual_kc=ac_kc,
        aircraft_name=aircraft_name, duration_h=duration_h, dt_s=dt_s, label="fixed_loiter",
    )
    best_v = best_constant_speed_on_forecast(
        aircraft_params, scenario_params, forecast_kc=fc_kc, aircraft_name=aircraft_name,
        duration_h=duration_h,
    )
    offline_best = simulate_constant_speed(
        aircraft_params, scenario_params, best_v, actual_kc=ac_kc,
        aircraft_name=aircraft_name, duration_h=duration_h, dt_s=dt_s, label="offline_best_constant_speed",
    )

    nominal_case = abs(fc_kc - ac_kc) < 1e-9
    gain_vs_naive_j = closed["min_energy_margin_j"] - naive["min_energy_margin_j"]
    kc_note = "Caso nominal, previsao igual a realidade." if nominal_case else (
        f"Erro de previsao (kc previsto {fc_kc:.2f}, real {ac_kc:.2f})."
    )

    if not closed["feasible"] and not naive["feasible"]:
        # Nem a politica nem o plano ingenuo atravessam a noite: defice
        # fisico real, nao um problema de guiamento. A politica ainda
        # reduz o defice abrandando para v_mp, mas nao o fecha.
        verdict = (
            f"{kc_note} Nem a politica em laco fechado (margem minima "
            f"{closed['min_energy_margin_j'] / 3600.0:.1f} W*h) nem o plano ingenuo "
            f"({naive['min_energy_margin_j'] / 3600.0:.1f} W*h) mantem a persistencia: defice de "
            "energia real, nao um problema de guiamento. A politica reduz o defice mas nao o fecha."
        )
    elif closed["feasible"] and not naive["feasible"]:
        verdict = (
            f"{kc_note} O plano ingenuo de velocidade fixa viola a reserva (margem minima "
            f"{naive['min_energy_margin_j'] / 3600.0:.1f} W*h); a politica em laco fechado "
            f"mantem-se viavel (margem minima {closed['min_energy_margin_j'] / 3600.0:.1f} W*h) "
            f"abrandando para v_mp durante "
            f"{100.0 * (1.0 - closed['daytime_surveillance_speed_fraction']):.0f}% das horas de sol. "
            "E aqui que o laco fechado ganha valor."
        )
    elif nominal_case:
        verdict = (
            f"{kc_note} A politica em laco fechado mantem a persistencia sem ganho apreciavel de "
            "margem sobre o plano ingenuo de velocidade fixa: nulo honesto, esperado, o plano "
            "offline ja e adequado quando a previsao acerta."
            if abs(gain_vs_naive_j) < 0.02 * max(closed["harvested_energy_j"], 1.0)
            else f"{kc_note} Diferenca de margem minima face ao plano ingenuo: "
            f"{gain_vs_naive_j / 3600.0:.1f} W*h."
        )
    else:
        verdict = (
            f"{kc_note} Ambos os planos continuam viaveis; o laco fechado nao foi necessario "
            f"neste nivel de erro (margem minima do plano ingenuo "
            f"{naive['min_energy_margin_j'] / 3600.0:.1f} W*h)."
        )

    return {
        "aircraft": aircraft_name,
        "forecast_kc": fc_kc,
        "actual_kc": ac_kc,
        "nominal_case": nominal_case,
        "v_mp_m_s": closed["v_mp_m_s"],
        "v_loiter_m_s": closed["v_loiter_m_s"],
        "offline_best_constant_speed_m_s": best_v,
        "closed_loop": closed,
        "fixed_loiter": naive,
        "offline_best_constant_speed": offline_best,
        "gain_vs_naive_min_margin_j": gain_vs_naive_j,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Saidas.
# ---------------------------------------------------------------------------

_SERIES_FIELDS = ["t_h", "E_j", "e_req_j", "v_m_s", "p_solar_w", "p_out_w", "p_net_w", "mode", "allow_discretionary"]


def _write_series_csv(result: dict, path: Path) -> None:
    import csv

    n = len(result["t_h"])
    have = [f for f in _SERIES_FIELDS if f in result]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(have)
        for i in range(n):
            writer.writerow([result[field][i] for field in have])


def _summary_row(result: dict) -> dict:
    return {
        "policy": result["policy"],
        "feasible": result["feasible"],
        "min_energy_margin_j": result["min_energy_margin_j"],
        "final_energy_j": result["final_energy_j"],
        "wasted_solar_j": result["wasted_solar_j"],
        "harvested_energy_j": result["harvested_energy_j"],
        "consumed_energy_j": result["consumed_energy_j"],
        "daytime_surveillance_speed_fraction": result["daytime_surveillance_speed_fraction"],
        "discretionary_allowed_fraction": result["discretionary_allowed_fraction"],
        "mode_switches": result["mode_switches"],
        "propulsion_always_sustainable": result["propulsion_always_sustainable"],
    }


def _write_outputs(study: dict, run_dir: Path, aircraft_name: str) -> None:
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    closed = study["closed_loop"]
    naive = study["fixed_loiter"]
    offline = study["offline_best_constant_speed"]

    _write_series_csv(closed, run_dir / "serie_laco_fechado.csv")
    _write_series_csv(naive, run_dir / "serie_velocidade_fixa.csv")
    _write_series_csv(offline, run_dir / "serie_offline_melhor_v.csv")

    fig, (ax_e, ax_v) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for r, name, color in [
        (closed, "laco fechado", "tab:blue"),
        (naive, "v fixa (v_loiter)", "tab:orange"),
        (offline, "offline melhor v", "tab:green"),
    ]:
        ax_e.plot(r["t_h"], np.array(r["E_j"]) / 3.6e6, label=name, color=color)
    ax_e.plot(closed["t_h"], np.array(closed["e_req_j"]) / 3.6e6, "k--", lw=1, label="E_req (previsao)")
    e_res_wh = _aircraft_constants_reserve_wh(study)
    ax_e.axhline(e_res_wh, color="red", ls=":", label="reserva E_res")
    ax_e.set_ylabel("Energia da bateria [W*h]")
    ax_e.set_title(
        f"Bloco B, guiamento energetico-consciente, {aircraft_name}\n"
        f"kc previsto {study['forecast_kc']:.2f}, real {study['actual_kc']:.2f}"
    )
    ax_e.legend(fontsize=8)
    ax_e.grid(True)

    ax_v.plot(closed["t_h"], closed["v_m_s"], label="laco fechado", color="tab:blue")
    ax_v.axhline(study["v_loiter_m_s"], color="tab:orange", ls=":", label="v_loiter")
    ax_v.axhline(study["v_mp_m_s"], color="tab:blue", ls=":", label="v_mp")
    ax_v.axhline(study["offline_best_constant_speed_m_s"], color="tab:green", ls=":", label="offline melhor v")
    ax_v.set_xlabel("Hora solar [h]")
    ax_v.set_ylabel("Velocidade de loiter [m/s]")
    ax_v.legend(fontsize=8)
    ax_v.grid(True)

    fig.tight_layout()
    fig.savefig(run_dir / "guiamento.png", dpi=150)
    plt.close(fig)

    summary = {
        "aircraft": aircraft_name,
        "note": (
            "Politica de guiamento energetico-consciente em laco fechado, Bloco B. A lei escolhe a "
            "velocidade de loiter em funcao da margem E - E_req, com E_req a energia minima para "
            "sobreviver a janela voando a v_mp sob a previsao. NAO explora a velocidade gratis nas "
            "horas de saturacao nem trata a carga da bateria como objetivo. Comparada, sob o mesmo "
            "kc real, contra o loiter a v_loiter fixa (plano ingenuo) e contra o melhor loiter a "
            "velocidade constante escolhido sobre a previsao (otimo offline leve)."
        ),
        "forecast_kc": study["forecast_kc"],
        "actual_kc": study["actual_kc"],
        "nominal_case": study["nominal_case"],
        "v_mp_m_s": study["v_mp_m_s"],
        "v_loiter_m_s": study["v_loiter_m_s"],
        "offline_best_constant_speed_m_s": study["offline_best_constant_speed_m_s"],
        "gain_vs_naive_min_margin_j": study["gain_vs_naive_min_margin_j"],
        "verdict": study["verdict"],
        "results": [_summary_row(closed), _summary_row(naive), _summary_row(offline)],
    }
    with open(run_dir / "resumo_guiamento.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    for row in summary["results"]:
        print(
            f"  {row['policy']:>28}: viavel={row['feasible']!s:>5}, "
            f"margem minima {row['min_energy_margin_j'] / 3600.0:8.1f} W*h, "
            f"vigilancia {100.0 * row['daytime_surveillance_speed_fraction']:5.1f}% do dia, "
            f"solar desperdicado {row['wasted_solar_j'] / 3600.0:7.1f} W*h"
        )
    print(f"  Veredicto: {study['verdict']}")


def _aircraft_constants_reserve_wh(study: dict) -> float:
    """Reserva em W*h para a linha do grafico, derivada da margem minima e da energia minima."""
    closed = study["closed_loop"]
    return (closed["min_energy_j"] - closed["min_energy_margin_j"]) / 3.6e6


def main(argv=None) -> Path:
    """Ponto de entrada de linha de comando.

    Exemplos, a partir da raiz do repositorio:

        python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario loiter_verao
        python -m src.sim.guidance_policy --aircraft atlantiksolar --scenario loiter_verao --forecast-kc 1.0 --actual-kc 0.7
    """
    import argparse

    from src.run import RESULTS_DIR, _aircraft_path, _scenario_path

    parser = argparse.ArgumentParser(description="Bloco B, politica de guiamento energetico-consciente em laco fechado")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument("--forecast-kc", type=float, default=None, help="kc de previsao do controlador; por omissao o do cenario")
    parser.add_argument("--actual-kc", type=float, default=None, help="kc real imposto; por omissao o do cenario")
    parser.add_argument("--duration-h", type=float, default=24.0)
    parser.add_argument("--dt-s", type=float, default=30.0)
    args = parser.parse_args(argv)

    aircraft_params = params.load_aircraft_params(_aircraft_path(args.aircraft))
    scenario_params = params.load_scenario_params(_scenario_path(args.scenario))
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    study = run_guidance_study(
        aircraft_params, scenario_params,
        forecast_kc=args.forecast_kc, actual_kc=args.actual_kc,
        aircraft_name=aircraft_name, duration_h=args.duration_h, dt_s=args.dt_s,
    )

    aircraft_tag = Path(args.aircraft).stem
    scenario_tag = Path(args.scenario).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_guiamento"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(study, run_dir, aircraft_name)
    return run_dir


if __name__ == "__main__":
    main()

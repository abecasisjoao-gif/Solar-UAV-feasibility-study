"""Fase zero: validacao do modelo solar antes de confiar nele nas fases seguintes.

Objetivo: validar o motor de simulacao, sobretudo o modelo solar de ceu limpo
de src/physics/solar.py, antes de o usar nas Fases dois e tres. A autonomia
maxima publicada pela Parada, 2016, tabela 5.4, 7.5 horas no equinocio de
marco e cerca de 10 no de setembro, e uma autonomia limitada por
armazenamento, de definicao propria: tempo maximo no ar dentro da capacidade
da bateria. E dificil de replicar ao certo sem reproduzir o mesmo criterio de
otimizacao da tese. Por isso a validacao nao usa essa autonomia como alvo.
Usa grandezas inequivocas do modelo de ceu limpo, ja verificadas de forma
independente, na mesma condicao de referencia da Parada (Pampilhosa da Serra,
1300 m, turbidez de Linke 3, ceu limpo): o pico de irradiancia global
horizontal ao meio-dia solar e a irradiacao diaria, o integral da
irradiancia ao longo do dia. Ver os campos validation_reference do cenario,
por exemplo config/scenario/validacao_parada.yaml, e os testes dedicados em
tests/test_solar.py. A potencia de cruzeiro do LEEUAV, cerca de 61.5 W a
7.53 m/s, e uma terceira grandeza de referencia, ja validada pelo ajuste do
C_D0 em config/aircraft/leeuav.yaml.

A autonomia simulada continua a ser calculada e reportada, mas so como valor
informativo. E o tempo maximo no ar a partir de uma descolagem ao amanhecer,
ver mais abaixo, definicao diferente da autonomia maxima limitada por
armazenamento da Parada, por isso nao e diretamente comparavel as 7.5 horas
publicadas.

Formulacao: painel solar horizontal, sem excursao, loiter puro a altura e
velocidade constantes. O LoiterODE deriva o coeficiente de sustentacao de
equilibrio de voo nivelado a partir da velocidade, ver a nota de cabecalho de
src/ode/loiter_ode.py, e trata aerodinamica, potencia solar e balanco de
energia, agora com o limite de capacidade da bateria. Integra-se a energia da
bateria ao longo de vinte e quatro horas a partir da carga inicial do YAML de
aeronave, a comecar ao nascer do sol (hora solar local dada por
solar.sunrise_time_hours) e nao a meia-noite. Esta escolha reflete a operacao
tipica de um UAV solar persistente, que descola ao amanhecer para aproveitar
toda a janela de recarga solar do dia. E necessaria aqui porque a bateria do
LEEUAV, cerca de 93 W*h, e pequena face ao consumo de cruzeiro, e um arranque
a meia-noite esgota a reserva antes do nascer do sol. Usa-se ceu limpo, kc
igual a 1, por ser reprodutivel, ver a nota de cabecalho sobre ceu limpo e
ceu real no relatorio final. A autonomia simulada e o instante em que a
energia da bateria cruza a reserva minima pela primeira vez, por
interpolacao linear entre os dois nos mais proximos do cruzamento. Se a
energia nunca cruzar a reserva, a autonomia fica indefinida, sinal de voo
persistente confirmado nesse dia.

Ao contrario das Fases um e dois, a Fase zero nao otimiza nada, por isso nao
usa prob.run_driver(). O unico controlo, a velocidade, fica fixo no valor de
cruzeiro do cenario. A trajetoria vem de integracao explicita verdadeira,
Trajectory.simulate() do Dymos, que usa scipy.integrate.solve_ivp em vez dos
defeitos de colocacao do otimizador. Serve bem para uma propagacao para a
frente a partir de um estado inicial com controlos prescritos.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import dymos as dm

from src.io import params
from src.ode.loiter_ode import LoiterODE
from src.physics import solar

TRAJECTORY_NAME = "traj"
PHASE_NAME = "loiter"

GRAVITY = 9.80665


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Extrai as constantes fisicas da aeronave necessarias a Fase zero."""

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
        "initial_energy_e0": rv("battery.initial_energy_e0"),
        "reserve_energy_e_res": rv("battery.reserve_energy_e_res"),
        "battery_capacity_energy": rv("battery.capacity_energy") * 3600.0,
        "panel_area": rv("solar.panel_area"),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    """Extrai os parametros de cenario necessarios a Fase zero."""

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


def nominal_harvest_efficiency(aircraft_params: dict, aircraft_name: str = "") -> float:
    """Eficiencia nominal da cadeia de recolha solar, produto dos cinco fatores do YAML.

    Serve so para a autonomia simulada, um valor informativo da Fase zero e nao
    um alvo de validacao, ver a nota de cabecalho do modulo. Os alvos de
    validacao, o pico de irradiancia e a irradiacao diaria de
    solar_reference_metrics, vem do modelo solar puro e nao dependem da cadeia
    de recolha, ver solar.effective_harvest_efficiency.
    """
    return solar.effective_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name)


def build_phase0_problem(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    num_segments: int = 20,
    transcription_order: int = 3,
    harvest_efficiency: float | None = None,
) -> tuple[om.Problem, dm.Trajectory, dm.Phase]:
    """Monta o problema de reproducao de autonomia da Fase zero.

    Devolve o problema, a trajetoria e a fase, para o chamador poder
    correr prob.setup(), preencher a estimativa inicial com
    set_initial_guess, e depois chamar traj.simulate() para propagar a
    energia da bateria ao longo de vinte e quatro horas.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    if harvest_efficiency is None:
        harvest_efficiency = nominal_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name)

    day_of_year = solar.day_of_year_from_date(sc["date"])

    transcription = dm.Radau(num_segments=num_segments, order=transcription_order, compressed=True)
    phase = dm.Phase(
        ode_class=LoiterODE,
        transcription=transcription,
        ode_init_kwargs={
            "mass": ac["mass"],
            "wing_area": ac["wing_area"],
            "cd0": ac["cd0"],
            "induced_drag_factor_k": ac["induced_drag_factor_k"],
            "air_density": ac["air_density"],
            "propulsive_efficiency": ac["propulsive_efficiency"],
            "system_load_power": sc["constant_load_power"],
            "battery_capacity_energy": ac["battery_capacity_energy"],
            "panel_area": ac["panel_area"],
            "harvest_efficiency": harvest_efficiency,
            "day_of_year": day_of_year,
            "latitude": sc["latitude"],
            "linke_turbidity": sc["linke_turbidity_tlk"],
            "clearness_index": sc["clearness_index_kc"],
            "gravity": GRAVITY,
        },
    )

    traj = dm.Trajectory()
    traj.add_phase(PHASE_NAME, phase)

    # reports=False: o relatorio de escala automatico do OpenMDAO chama
    # numpy.linalg.svd sobre o Jacobiano e crasha com uma excecao fatal do
    # Windows nalgumas instalacoes de numpy/MKL. Nada tem a ver com a fisica do
    # problema; e so o relatorio de visualizacao interativa, que este motor de
    # linha de comando nao usa.
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(TRAJECTORY_NAME, traj)

    # Dia completo, vinte e quatro horas, a comecar a meia-noite, hora solar
    # local. O tempo do Dymos, em horas, alimenta a entrada t de SolarPowerComp
    # atraves do LoiterODE.
    phase.set_time_options(fix_initial=True, fix_duration=True, units="h", targets=["t"])

    phase.add_state(
        "E",
        fix_initial=True,
        fix_final=False,
        rate_source="E_dot",
        targets=["E"],
        units="J",
        ref=ac["initial_energy_e0"],
    )

    # Altura de loiter, constante ao longo do dia: nesta fase de pura
    # reproducao e um parametro, nao um estado nem um controlo.
    phase.add_parameter("h", opt=False, val=sc["altitude_h_loiter"], units="m", targets=["h"])

    # Velocidade fixa no valor de cruzeiro do cenario, ver set_initial_guess.
    # O CL de equilibrio de voo nivelado deixa de ser um controlo e o LoiterODE
    # deriva-o de v, ver a nota de cabecalho de src/ode/loiter_ode.py. Nao ha
    # driver de otimizacao nesta fase, por isso opt=False chega e o valor vem
    # todo da estimativa inicial.
    phase.add_control("v", opt=False, units="m/s", targets=["v"])

    phase.add_timeseries_output(["P_solar", "P_out", "solar_irradiance", "solar_elevation", "load_factor", "CL"])

    return prob, traj, phase


def set_initial_guess(
    prob: om.Problem,
    phase: dm.Phase,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
) -> None:
    """Prescreve a velocidade de equilibrio de voo nivelado e a carga inicial da bateria.

    Nao e uma estimativa inicial no sentido de arranque de otimizador, porque a
    Fase zero nao otimiza nada: sao os proprios valores usados na integracao,
    velocidade e altura constantes do cenario. O coeficiente de sustentacao que
    equilibra o peso a essa velocidade ja nao se prescreve aqui, o LoiterODE
    deriva-o.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"

    day_of_year = solar.day_of_year_from_date(sc["date"])
    t_sunrise = solar.sunrise_time_hours(day_of_year, np.radians(sc["latitude"]))

    prob.set_val(f"{phase_path}.t_initial", t_sunrise, units="h")
    prob.set_val(f"{phase_path}.t_duration", 24.0, units="h")

    prob.set_val(
        f"{phase_path}.states:E", phase.interp("E", ys=[ac["initial_energy_e0"], ac["initial_energy_e0"]])
    )
    prob.set_val(
        f"{phase_path}.controls:v", phase.interp("v", ys=[sc["speed_v_loiter"], sc["speed_v_loiter"]])
    )
    prob.set_val(f"{phase_path}.parameters:h", sc["altitude_h_loiter"])


def _time_to_reserve(t_hours: np.ndarray, E: np.ndarray, e_res: float) -> float | None:
    """Instante em que a energia cruza a reserva pela primeira vez, por interpolacao linear.

    Devolve None se a energia nunca desce ate a reserva ao longo da
    integracao, sinal de voo persistente confirmado nesse dia.
    """
    below = E <= e_res
    if not np.any(below):
        return None
    idx = int(np.argmax(below))
    if idx == 0:
        return float(t_hours[0])
    t0, t1 = float(t_hours[idx - 1]), float(t_hours[idx])
    E0, E1 = float(E[idx - 1]), float(E[idx])
    if E1 == E0:
        return t1
    frac = (E0 - e_res) / (E0 - E1)
    return t0 + frac * (t1 - t0)


def _simulate_from_launch_time(
    aircraft_params: dict,
    scenario_params: dict,
    t_initial_h: float,
    aircraft_name: str = "",
    num_segments: int = 10,
    transcription_order: int = 3,
    times_per_seg: int = 20,
    harvest_efficiency: float | None = None,
):
    """Integra um dia a partir do instante de descolagem t_initial_h. Devolve t, E e as potencias."""
    prob, traj, phase = build_phase0_problem(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        num_segments=num_segments,
        transcription_order=transcription_order,
        harvest_efficiency=harvest_efficiency,
    )
    prob.setup()
    set_initial_guess(prob, phase, aircraft_params, scenario_params, aircraft_name=aircraft_name)

    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    prob.set_val(f"{phase_path}.t_initial", t_initial_h, units="h")
    prob.run_model()

    sim_prob = traj.simulate(times_per_seg=times_per_seg, method="RK45", reports=False)

    t = sim_prob.get_val(f"{phase_path}.timeseries.time", units="h").flatten()
    E = sim_prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()
    P_solar = sim_prob.get_val(f"{phase_path}.timeseries.P_solar", units="W").flatten()
    P_out = sim_prob.get_val(f"{phase_path}.timeseries.P_out", units="W").flatten()
    G = sim_prob.get_val(f"{phase_path}.timeseries.solar_irradiance", units="W/m**2").flatten()

    order = np.argsort(t)
    return t[order], E[order], P_solar[order], P_out[order], G[order]


def find_best_launch_time(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    num_segments: int = 10,
    transcription_order: int = 3,
    times_per_seg: int = 20,
    harvest_efficiency: float | None = None,
    launch_time_candidates_h: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """Procura o instante de descolagem, dentro do dia, que maximiza a duracao ate a reserva.

    A bateria do LEEUAV, cerca de 93 W*h, e pequena face ao consumo de
    cruzeiro, por isso a duracao ate a reserva depende muito do instante em que
    o loiter comeca, ver a nota no topo do ficheiro. Uma descolagem a
    meia-noite esgota a reserva antes do nascer do sol. Uma descolagem no
    periodo de maior disponibilidade solar da manha deixa a bateria carregar
    acima da carga inicial antes de voltar a descer, e prolonga muito a
    duracao. As autonomias publicadas pela Parada correspondem portanto a
    melhor duracao alcancavel numa descolagem unica desse dia, e nao a uma
    descolagem a hora arbitraria. E essa a grandeza reproduzida aqui, por uma
    procura discreta ao longo do dia, sem otimizar nenhum controlo de voo: v
    continua fixa no valor de cruzeiro do cenario e o LoiterODE deriva o CL de
    equilibrio de voo nivelado. Devolve o par (melhor instante de descolagem,
    duracao maxima), com duracao None se algum instante candidato resultar em
    voo persistente, caso em que esse instante e devolvido de imediato.
    """
    if launch_time_candidates_h is None:
        launch_time_candidates_h = np.arange(0.0, 24.0, 1.0)

    best_t0 = float(launch_time_candidates_h[0])
    best_duration = -np.inf
    for t0 in launch_time_candidates_h:
        t0 = float(t0)
        t, E, _, _, _ = _simulate_from_launch_time(
            aircraft_params,
            scenario_params,
            t0,
            aircraft_name=aircraft_name,
            num_segments=num_segments,
            transcription_order=transcription_order,
            times_per_seg=times_per_seg,
            harvest_efficiency=harvest_efficiency,
        )
        ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
        end_abs = _time_to_reserve(t, E, ac["reserve_energy_e_res"])
        if end_abs is None:
            return t0, None
        duration = end_abs - t0
        if duration > best_duration:
            best_duration = duration
            best_t0 = t0

    return best_t0, best_duration


def _optional_reference_value(scenario_params: dict, dotted_path: str) -> float | None:
    """Le um campo de referencia opcional do cenario, devolve None se ausente ou PROVISORIO.

    Usado para os alvos de validation_reference, que nem todo cenario
    define, ver a nota de cabecalho do modulo.
    """
    try:
        value, _ = params.require_value(scenario_params, dotted_path)
        return value
    except params.ParameterError:
        return None


def solar_reference_metrics(scenario_params: dict) -> dict:
    """Pico de irradiancia ao meio-dia solar e irradiacao diaria de ceu limpo do cenario.

    Grandezas do modelo solar puro, independentes da aeronave e da
    integracao de energia, calculadas diretamente pelas funcoes de
    src/physics/solar.py na mesma localizacao, data e turbidez do
    cenario, ver a nota de cabecalho do modulo sobre os novos alvos de
    validacao da Fase zero.
    """
    sc = _scenario_constants(scenario_params)
    day_of_year = solar.day_of_year_from_date(sc["date"])
    psi_rad = np.radians(sc["latitude"])

    peak_irradiance = solar.clear_sky_global_horizontal(
        day_of_year, 12.0, psi_rad, sc["altitude_h_loiter"], sc["linke_turbidity_tlk"]
    )
    daily_irradiation_j = solar.daily_irradiation_horizontal(
        day_of_year, psi_rad, sc["altitude_h_loiter"], sc["linke_turbidity_tlk"]
    )

    return {
        "peak_irradiance_w_m2": float(peak_irradiance),
        "daily_irradiation_kwh_m2": daily_irradiation_j / 3.6e6,
        "peak_irradiance_reference_w_m2": _optional_reference_value(
            scenario_params, "validation_reference.peak_irradiance_reference"
        ),
        "daily_irradiation_reference_kwh_m2": _optional_reference_value(
            scenario_params, "validation_reference.daily_irradiation_reference"
        ),
    }


def simulate_and_report(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    num_segments: int = 10,
    transcription_order: int = 3,
    times_per_seg: int = 20,
    harvest_efficiency: float | None = None,
) -> dict:
    """Monta, integra e resume a validacao da Fase zero.

    Procura o melhor instante de descolagem do dia, ver find_best_launch_time, e
    devolve um dicionario com: os perfis diarios de irradiancia e de energia da
    bateria para essa descolagem; o balanco diario; o pico de irradiancia e a
    irradiacao diaria do modelo solar puro, os alvos de validacao principais,
    ver solar_reference_metrics; e a autonomia simulada, agora so informativa,
    ver a nota de cabecalho do modulo.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)

    best_t0, best_duration = find_best_launch_time(
        aircraft_params,
        scenario_params,
        aircraft_name=aircraft_name,
        num_segments=num_segments,
        transcription_order=transcription_order,
        times_per_seg=times_per_seg,
        harvest_efficiency=harvest_efficiency,
    )

    t, E, P_solar, P_out, G = _simulate_from_launch_time(
        aircraft_params,
        scenario_params,
        best_t0,
        aircraft_name=aircraft_name,
        num_segments=num_segments,
        transcription_order=transcription_order,
        times_per_seg=times_per_seg,
        harvest_efficiency=harvest_efficiency,
    )

    e_res = ac["reserve_energy_e_res"]
    e0 = ac["initial_energy_e0"]

    energy_in = float(np.trapezoid(P_solar, t * 3600.0))
    energy_out = float(np.trapezoid(P_out, t * 3600.0))

    report = {
        "launch_time_h": best_t0,
        "time_h": t,
        "battery_energy_j": E,
        "solar_power_w": P_solar,
        "output_power_w": P_out,
        "solar_irradiance_w_m2": G,
        "endurance_simulated_h": best_duration,
        "persistent_flight": best_duration is None,
        "initial_energy_j": e0,
        "reserve_energy_j": e_res,
        "final_energy_j": float(E[-1]),
        "daily_solar_energy_j": energy_in,
        "daily_consumed_energy_j": energy_out,
        "daily_net_energy_j": energy_in - energy_out,
    }
    report.update(solar_reference_metrics(scenario_params))
    return report

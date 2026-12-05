"""Fase dois: loiter com balanco solar e painel horizontal.

Objetivo: otimizar um loiter de vigilancia de vinte e quatro horas, com painel
solar horizontal fixo, sem pranchamento, a uma altura de loiter fixa vinda do
cenario. O otimizador escolhe a velocidade de voo dentro do envelope para
maximizar a margem de energia liquida acumulada ao longo do dia. A Fase zero
apenas reproduz um numero publicado, com velocidade fixa no valor de cruzeiro;
a Fase dois deixa o otimizador escolher a melhor estrategia de velocidade,
ligando o mesmo LoiterODE de src/ode/loiter_ode.py, ja validado na Fase zero.

Estados e controlos: dois estados de energia, ver a nota sobre o objetivo
abaixo, e a velocidade v como unico controlo de voo, variavel ao longo do dia.
O otimizador pode, por exemplo, voar mais devagar de noite para poupar energia
e mais depressa de dia. O coeficiente de sustentacao deixa de ser um controlo
independente: o LoiterODE deriva-o de v, com voo nivelado exato por
construcao, ver a nota de cabecalho desse modulo. A altura h e um parametro
escalar do cenario, constante ao longo do dia e nao uma variavel de
otimizacao, lido de loiter.altitude_h_loiter como na Fase zero, ver a nota
abaixo sobre porque a altura deixou de ser variavel de projeto. O painel
mantem-se horizontal em toda a fase, ver o gancho para a Fase tres em
src/physics/solar.py.

Restricoes: os mesmos limites de caixa de velocidade e altura da Fase um, mais
o envelope de coeficiente de sustentacao entre cl_min e cl_max, imposto como
restricao de trajeto sobre o CL calculado, para o voo ficar na zona
admissivel, longe da perda. A energia real da bateria fica sempre acima da
reserva minima, imposta como limite inferior do proprio estado E, como na Fase
um. Ja nao ha restricao de load_factor: o voo nivelado e exato por construcao,
ver a nota de cabecalho de src/ode/loiter_ode.py, e deixou de ser preciso
amarrar v e CL por uma restricao de igualdade aproximada. Essa restricao era a
fonte da falha de convergencia do SLSQP (derivada direcional positiva, modo de
saida 8) que a formulacao atual evita. O balanco de potencia solar do painel
horizontal entra pelo LoiterODE, que ja liga o SolarPowerComp.

Objetivo, dois estados de energia para evitar um objetivo que satura:

A energia real da bateria, estado E, tem um teto de capacidade, ver a nota de
cabecalho de src/ode/loiter_ode.py. Em ceu limpo a bateria enche ao meio-dia e
a energia final fica presa nesse teto. O objetivo fica plano, com gradiente
quase nulo, e o otimizador nao tem direcao de descida: foi a segunda causa de
raiz da falha de convergencia. Por isso a Fase dois mantem E, com o teto, so
para a restricao de reserva minima, e acrescenta um segundo estado, E_margin,
a margem de energia liquida acumulada, com taxa P_net (o mesmo balanco
potencia solar menos potencia de saida, mas sem limitacao de carga). E_margin
e suave e nao satura, e o objetivo passa a ser maximizar o seu valor final. Se
a margem final e positiva, o balanco energetico do dia e favoravel; se e
negativa, fica o defice quantificado. A diferenca entre a margem final e a
energia liquida real, E final menos E inicial, mostra quanta energia solar se
perde por a bateria pequena nao a conseguir guardar, reportada em src/run.py.

Nota sobre a altura de loiter ser fixa e nao otimizada:

Com o painel horizontal, a potencia solar disponivel e a potencia necessaria
ao voo aumentam suavemente com a altitude: a primeira porque ha menos
atmosfera a atravessar e mais irradiancia, a segunda porque o ar e menos
denso. Este compromisso favorece sempre subir dentro do envelope, por isso,
quando e variavel de otimizacao, a altura otima e sempre o teto do envelope de
voo, uma solucao encostada a um limite que nao diz nada de novo. Combinada com
um objetivo quase plano quando ja se voa perto da potencia minima, essa
solucao colada ao teto faz o SLSQP esgotar o limite de iteracoes em vez de
convergir (modo de saida nove). Por isso a altura de loiter passou a ser um
parametro de cenario fixo, como na Fase zero: uma escolha operacional, perto
da zona de vigilancia e dentro do espaco aereo permitido, e nao uma grandeza a
maximizar contra o envelope. Para estudar o compromisso entre altitude e
energia sem reintroduzir esta patologia, corre-se a Fase dois varias vezes,
cada uma com uma altura de loiter fixa diferente, e compara-se a margem de
energia diaria entre as corridas. E uma varredura externa ao otimizador em
vez de uma variavel de projeto interna. Nao esta implementada, fica como nota
para trabalho futuro.

Nota sobre ceu limpo e ceu real: o ceu limpo, indice climatologico kc igual a
1, e um limite otimista de energia disponivel. O parametro clearness_index, se
indicado, sobrepoe-se ao kc do cenario, para correr a mesma fase duas vezes,
uma em ceu limpo e outra com um kc real climatologico menor, e comparar as
duas energias finais. Ver src/run.py, onde essa comparacao e reportada no
resumo da corrida.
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

# Inicio da janela de vinte e quatro horas, hora solar local. Ao meio-dia a
# bateria cheia e um estado plausivel em ceu limpo e a noite fica inteira
# dentro da janela. A meia-noite so se contava meia noite de descarga.
WINDOW_START_H = 12.0


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Extrai as constantes fisicas da aeronave necessarias a Fase dois."""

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
        "cl_min": rv("aerodynamics.cl_min"),
        "cl_max": rv("aerodynamics.cl_max"),
        "v_min": rv("flight_envelope.v_min"),
        "v_max": rv("flight_envelope.v_max"),
        "initial_energy_e0": rv("battery.initial_energy_e0"),
        "reserve_energy_e_res": rv("battery.reserve_energy_e_res"),
        "battery_capacity_energy": rv("battery.capacity_energy") * 3600.0,
        "panel_area": rv("solar.panel_area"),
        "harvest_efficiency": solar.effective_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    """Extrai os parametros de cenario necessarios a Fase dois."""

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


def build_phase2_problem(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    num_segments: int = 20,
    transcription_order: int = 3,
    clearness_index: float | None = None,
) -> tuple[om.Problem, dm.Phase]:
    """Monta o problema de otimizacao do loiter solar da Fase dois.

    Devolve o problema e a fase, prontos a receber um driver e correr,
    tal como build_phase1_problem em src/phases/phase1_excursion.py.
    clearness_index, se indicado, sobrepoe-se ao kc do cenario, ver a
    nota de ceu limpo e ceu real no topo do ficheiro.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    kc = sc["clearness_index_kc"] if clearness_index is None else clearness_index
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
            "harvest_efficiency": ac["harvest_efficiency"],
            "day_of_year": day_of_year,
            "latitude": sc["latitude"],
            "linke_turbidity": sc["linke_turbidity_tlk"],
            "clearness_index": kc,
            "gravity": GRAVITY,
        },
    )

    traj = dm.Trajectory()
    traj.add_phase(PHASE_NAME, phase)

    # reports=False: evita o relatorio de escala automatico do OpenMDAO,
    # que crasha por causa de numpy.linalg.svd nalgumas instalacoes de
    # numpy/MKL no Windows, ver a nota equivalente em phase0_reproduce.py.
    prob = om.Problem(reports=False)
    prob.model.add_subsystem(TRAJECTORY_NAME, traj)

    # Vinte e quatro horas a partir de WINDOW_START_H.
    phase.set_time_options(fix_initial=True, initial_val=WINDOW_START_H, fix_duration=True, units="h", targets=["t"])

    # Energia real da bateria, com o teto de capacidade do LoiterODE. So serve
    # a restricao de reserva minima, ver a nota de cabecalho do modulo sobre o
    # objetivo em dois estados.
    phase.add_state(
        "E",
        fix_initial=True,
        fix_final=False,
        rate_source="E_dot",
        targets=["E"],
        units="J",
        lower=ac["reserve_energy_e_res"],
        ref=ac["initial_energy_e0"],
    )

    # Margem de energia liquida acumulada, sem teto de capacidade, com
    # rate_source P_net. E o objetivo de otimizacao, ver a nota de cabecalho do
    # modulo. Arranca em zero e acumula o balanco potencia solar menos potencia
    # de saida ao longo do dia, sem depender do valor absoluto da energia da
    # bateria.
    phase.add_state(
        "E_margin",
        fix_initial=True,
        fix_final=False,
        rate_source="P_net",
        units="J",
        ref=ac["initial_energy_e0"],
    )

    # Altura de loiter: parametro de cenario fixo, constante ao longo do dia e
    # nao variavel de otimizacao, como na Fase zero. Ver a nota de cabecalho do
    # modulo sobre porque otimizar a altura nao diz nada de novo: a resposta e
    # sempre o teto do envelope.
    phase.add_parameter(
        "h",
        opt=False,
        val=sc["altitude_h_loiter"],
        units="m",
        targets=["h"],
    )

    # A continuidade de valor entre segmentos ja esta garantida pela
    # transcricao comprimida (compressed=True acima): os nos de fronteira de
    # segmento partilham a mesma variavel. A continuidade de derivada fica
    # desligada porque nao ha razao fisica para exigir suavidade da taxa de
    # variacao deste controlo num loiter quase-estacionario, e ligada por
    # omissao satura o SLSQP com mais restricoes de igualdade do que variaveis
    # de projeto. A velocidade e o unico controlo de voo; o coeficiente de
    # sustentacao deixou de ser um controlo independente, ver a nota de
    # cabecalho do modulo.
    phase.add_control(
        "v",
        units="m/s",
        lower=ac["v_min"],
        upper=ac["v_max"],
        ref=sc["speed_v_loiter"],
        continuity=True,
        rate_continuity=False,
    )

    # Envelope de coeficiente de sustentacao: restricao de trajeto sobre o CL
    # que o LoiterODE calcula a partir de v, para o voo ficar na zona
    # admissivel, longe da perda. Ja nao ha restricao de load_factor, o voo
    # nivelado e exato por construcao, ver a nota de cabecalho de
    # src/ode/loiter_ode.py.
    phase.add_path_constraint("CL", lower=ac["cl_min"], upper=ac["cl_max"])

    phase.add_objective("E_margin", loc="final", ref=-ac["initial_energy_e0"])

    phase.add_timeseries_output(
        ["P_solar", "P_out", "P_net", "solar_irradiance", "solar_elevation", "L", "D", "CL", "load_factor"]
    )

    return prob, phase


def _guess_energy_trajectory(
    ac: dict, sc: dict, cl_level: float, day_of_year: int, n_points: int = 97
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perfil diario de energia por integracao trapezoidal simples, a velocidade e CL de cruzeiro.

    Serve so de estimativa inicial dos estados E e E_margin para o SLSQP.
    Calcula-se diretamente das funcoes de src/physics/solar.py, sem passar pelo
    OpenMDAO, que seria mais lento para gerar uma estimativa. Sem ela, uma
    energia constante ao longo do dia fica muito longe de satisfazer a dinamica
    real, os defeitos de colocacao no ponto de partida sao grandes e o SLSQP
    falha logo na primeira iteracao com restricoes de desigualdade
    incompativeis, ver a nota sobre a contagem de graus de liberdade acima de
    build_phase2_problem.

    Devolve a fracao de tempo, a estimativa de E, com teto de reserva, e a
    estimativa de E_margin, sem teto. Ambas vem da mesma integracao
    trapezoidal; E difere so por partir de e0 em vez de zero e por ser limitada
    por baixo, ver a nota abaixo.
    """
    t_hours = WINDOW_START_H + np.linspace(0.0, 24.0, n_points)
    psi_rad = np.radians(sc["latitude"])

    G = solar.clear_sky_global_horizontal(
        day_of_year, t_hours, psi_rad, sc["altitude_h_loiter"], sc["linke_turbidity_tlk"]
    ) * sc["clearness_index_kc"]
    P_solar = ac["harvest_efficiency"] * ac["panel_area"] * G

    v = sc["speed_v_loiter"]
    CD = ac["cd0"] + ac["induced_drag_factor_k"] * cl_level**2
    D = 0.5 * ac["air_density"] * v**2 * ac["wing_area"] * CD
    P_out = D * v / ac["propulsive_efficiency"] + sc["constant_load_power"]

    E_dot = P_solar - P_out
    E_margin_guess = np.concatenate(([0.0], np.cumsum(
        0.5 * (E_dot[1:] + E_dot[:-1]) * np.diff(t_hours) * 3600.0
    )))
    E_guess = ac["initial_energy_e0"] + E_margin_guess

    # A Fase dois deixa v livre, ao contrario desta estimativa, que usa
    # velocidade e CL de cruzeiro fixos. Esta pre-integracao pode descer bem
    # abaixo da reserva quando o consumo de cruzeiro e alto face a bateria, ver
    # a mesma observacao na Fase zero. Sem clipe, a variavel de projeto E
    # arrancaria fora dos seus limites de caixa, que ja incluem a reserva como
    # limite inferior, e isso dificulta o arranque do SLSQP. O clipe so afeta a
    # estimativa inicial de E, nunca E_margin nem a dinamica real avaliada pelo
    # otimizador.
    E_guess = np.clip(E_guess, ac["reserve_energy_e_res"] + 1.0, None)
    return (t_hours - WINDOW_START_H) / 24.0, E_guess, E_margin_guess


def set_initial_guess(
    prob: om.Problem,
    phase: dm.Phase,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
) -> None:
    """Estimativa inicial: altura e velocidade do cenario, energia e margem pre-integradas.

    A energia usa uma pre-integracao simples a velocidade de cruzeiro
    constante, ver _guess_energy_trajectory, em vez de uma energia constante.
    Parte assim de um ponto muito mais perto de satisfazer a dinamica real, e o
    SLSQP consegue arrancar. cl_level so entra aqui para estimar o arrasto de
    cruzeiro dessa pre-integracao, porque o CL deixou de ser um controlo, ver a
    nota de cabecalho do modulo.
    """
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"

    prob.set_val(f"{phase_path}.t_initial", WINDOW_START_H, units="h")
    prob.set_val(f"{phase_path}.t_duration", 24.0, units="h")

    cl_level = (2.0 * ac["mass"] * GRAVITY) / (ac["air_density"] * sc["speed_v_loiter"] ** 2 * ac["wing_area"])
    cl_level = float(np.clip(cl_level, ac["cl_min"], ac["cl_max"]))

    day_of_year = solar.day_of_year_from_date(sc["date"])
    xs_fraction, E_guess, E_margin_guess = _guess_energy_trajectory(ac, sc, cl_level, day_of_year)

    prob.set_val(f"{phase_path}.states:E", phase.interp("E", xs=xs_fraction, ys=E_guess))
    prob.set_val(f"{phase_path}.states:E_margin", phase.interp("E_margin", xs=xs_fraction, ys=E_margin_guess))
    prob.set_val(
        f"{phase_path}.controls:v", phase.interp("v", ys=[sc["speed_v_loiter"], sc["speed_v_loiter"]])
    )
    prob.set_val(f"{phase_path}.parameters:h", sc["altitude_h_loiter"])

"""Fase um: excursao em plano vertical a partir de um loiter de vigilancia.

Formulacao completa: problema de controlo otimo transcrito por colocacao
direta com o Dymos. Ver docs/formulacao_excursao.md para a descricao
matematica completa. Este modulo so monta o problema e nao conhece nomes
concretos de aeronave; todos os valores fisicos vem dos dicionarios de
parametros ja carregados e validados pelo chamador, tipicamente src/run.py.

Sobre a condicao de observacao, restricao de ponto interior:

O Dymos nao suporta nativamente uma restricao de fronteira num instante
interior livre dentro de uma unica fase: a API add_boundary_constraint so
aceita loc igual a initial ou final. A alternativa mais geral e correta para o
caso assimetrico e dividir a excursao em duas fases Dymos dentro da mesma
Trajectory, uma de ida e outra de regresso, ligadas por uma restricao de
continuidade no ponto de encontro. A restricao de fronteira genuina, x igual a
r e h menor ou igual a h_obs, aplica-se entao na fronteira final da fase de
ida ou inicial da de regresso. Esta e a estrutura multi-fase prevista no
desenho, preparada para uma extensao futura, ver o stub em
src/phases/phase2_loiter_solar.py para um padrao semelhante de duas fases
ligadas.

Na Fase um, como pedido, mantem-se uma unica fase Dymos. A condicao de
observacao impoe-se diretamente sobre a saida de timeseries, no no da malha de
colocacao mais proximo do meio da duracao da fase, tau igual a zero em tempo
normalizado. As condicoes de fronteira desta excursao sao simetricas (parte e
regressa ao mesmo estado de loiter), por isso e razoavel esperar que o ponto
de observacao caia perto do meio da duracao otima. E uma simplificacao de
modelagem, valida para esta formulacao simetrica de ida e volta. Deixa de
servir se a dinamica deixar de ser simetrica, por exemplo com vento
persistente ou perfis de subida e descida muito diferentes, e nesse caso deve
usar-se a alternativa multi-fase acima.

Sobre o significado do estado x, distancia percorrida e nao posicao com sinal:

Com x_dot = v cos(gamma) e gamma limitado a um intervalo realista de angulo de
trajetoria, bem longe de mais ou menos noventa graus, o cosseno nunca muda de
sinal e x e necessariamente nao decrescente ao longo de toda a fase. Estas
equacoes nao tem nenhum mecanismo de guinada que inverta o sentido do
movimento horizontal. Por isso x e a distancia percorrida ao longo da
trajetoria desde o loiter, e nao uma coordenada cartesiana com sinal fixa no
referencial de terra. A excursao de ida e volta modela-se com x a crescer de
zero, na partida, ate r, na observacao a meio da fase, e a continuar a crescer
ate 2r, no regresso ao loiter no final da fase. A guinada de cento e oitenta
graus que na realidade devolve a aeronave a direcao do loiter, depois de
observar o alvo, nao entra nestas equacoes de plano vertical. Assume-se
instantanea e sem custo energetico relevante, como e habitual em problemas de
alcance ida e volta na literatura de otimizacao de trajetoria. A distancia
fisica ao loiter, para tracar e ler a solucao, obtem-se por reflexao em torno
do ponto de observacao: distancia_ao_loiter(t) = r menos valor absoluto de
x(t) menos r.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import dymos as dm

from src.io import params
from src.ode.excursion_ode import ExcursionODE

TRAJECTORY_NAME = "traj"
PHASE_NAME = "excursion"

GRAVITY = 9.80665


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Extrai as constantes fisicas da aeronave necessarias a Fase um.

    Falha cedo, com o nome do campo em falta, se algum valor necessario ainda
    estiver por preencher (PROVISORIO) no ficheiro YAML.
    """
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
        "v_min": rv("flight_envelope.v_min"),
        "v_max": rv("flight_envelope.v_max"),
        "gamma_min": rv("flight_envelope.gamma_min"),
        "gamma_max": rv("flight_envelope.gamma_max"),
        "load_factor_max_n": rv("flight_envelope.load_factor_max_n"),
        "h_min": rv("flight_envelope.h_min"),
        "h_max": rv("flight_envelope.h_max"),
        "initial_energy_e0": rv("battery.initial_energy_e0"),
        "reserve_energy_e_res": rv("battery.reserve_energy_e_res"),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    """Extrai os parametros de cenario necessarios a Fase um."""
    def rv(path):
        value, _ = params.require_value(scenario_params, path)
        return value

    return {
        "radius_r": rv("excursion.radius_r"),
        "observation_altitude_h_obs": rv("excursion.observation_altitude_h_obs"),
        "altitude_h_loiter": rv("loiter.altitude_h_loiter"),
        "speed_v_loiter": rv("loiter.speed_v_loiter"),
    }


def _midpoint_node_index(transcription) -> int:
    """Indice, na saida de timeseries, do no da malha mais proximo do meio da duracao da fase."""
    node_ptau = transcription.grid_data.node_ptau
    return int(np.argmin(np.abs(node_ptau)))


def build_phase1_problem(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    num_segments: int = 10,
    transcription_order: int = 3,
) -> tuple[om.Problem, dm.Phase]:
    """Monta o problema de otimizacao da Fase um, pronto para receber um driver e correr.

    Devolve o problema e o objeto da fase Dymos, este ultimo necessario para
    gerar a estimativa inicial em set_initial_guess. num_segments tem de ser
    par, para a malha de colocacao ter um no exatamente a meio da duracao da
    fase, tau igual a zero, usado para impor a condicao de observacao.
    """
    if num_segments % 2 != 0:
        raise ValueError("num_segments tem de ser par, para haver um no exatamente a meio da fase")

    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    transcription = dm.Radau(num_segments=num_segments, order=transcription_order, compressed=True)
    mid_idx = _midpoint_node_index(transcription)

    phase = dm.Phase(
        ode_class=ExcursionODE,
        transcription=transcription,
        ode_init_kwargs={
            "mass": ac["mass"],
            "wing_area": ac["wing_area"],
            "cd0": ac["cd0"],
            "induced_drag_factor_k": ac["induced_drag_factor_k"],
            "air_density": ac["air_density"],
            "propulsive_efficiency": ac["propulsive_efficiency"],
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

    # Tempo final livre. A duracao nominal estima-se por uma ida e volta em
    # linha reta a velocidade de loiter e serve so para dimensionar limites
    # largos de duracao, nao para fixar o tempo.
    t_nominal = 2.0 * sc["radius_r"] / sc["speed_v_loiter"]
    phase.set_time_options(
        fix_initial=True,
        duration_bounds=(0.25 * t_nominal, 4.0 * t_nominal),
        duration_ref=t_nominal,
        units="s",
    )

    # Estados. x e a distancia percorrida e nao a posicao com sinal, ver a nota
    # no topo do ficheiro; por isso o valor final de x e 2r, a distancia total
    # percorrida numa ida e volta, e nao zero. Ao contrario dos restantes
    # estados, o final de x fica livre, sujeito a uma restricao de fronteira
    # explicita, em vez de fixo a partir de uma estimativa inicial. Assim o
    # valor 2r fica claro e nao depende em silencio do que se passar como
    # estimativa inicial.
    phase.add_state("x", fix_initial=True, fix_final=False, rate_source="x_dot", units="m", ref=sc["radius_r"])
    phase.add_state(
        "h",
        fix_initial=True,
        fix_final=True,
        rate_source="h_dot",
        units="m",
        lower=ac["h_min"],
        upper=ac["h_max"],
        ref=max(sc["altitude_h_loiter"], 1.0),
    )
    phase.add_state(
        "v",
        fix_initial=True,
        fix_final=True,
        rate_source="v_dot",
        units="m/s",
        lower=ac["v_min"],
        upper=ac["v_max"],
        ref=sc["speed_v_loiter"],
    )
    phase.add_state(
        "gamma",
        fix_initial=True,
        fix_final=True,
        rate_source="gamma_dot",
        units="rad",
        lower=ac["gamma_min"],
        upper=ac["gamma_max"],
    )
    phase.add_state(
        "E",
        fix_initial=True,
        fix_final=False,
        rate_source="E_dot",
        units="J",
        lower=ac["reserve_energy_e_res"],
        ref=ac["initial_energy_e0"],
    )

    # Condicoes de fronteira, partida e regresso ao loiter. Com fix_initial e
    # fix_final a True em h, v e gamma, estes valores ja ficam fixos ao valor da
    # estimativa inicial sem entrarem como variaveis de projeto, por isso nao se
    # repetem aqui como restricoes. Em x, o valor final e uma restricao de
    # fronteira genuina, ver a nota sobre x acima.
    phase.add_boundary_constraint("x", loc="final", equals=2.0 * sc["radius_r"], units="m")

    # Controlos.
    phase.add_control("CL", units=None, lower=ac["cl_min"], upper=ac["cl_max"])
    phase.add_control("P", units="W", lower=0.0, upper=ac["power_max"], ref=ac["power_max"])

    # Restricao de trajeto sobre o fator de carga. As restantes (v, gamma, h e
    # E maior ou igual a reserva) entram como limites de caixa nos estados acima.
    phase.add_path_constraint(
        "load_factor", lower=-ac["load_factor_max_n"], upper=ac["load_factor_max_n"]
    )

    # Objetivo: minimizar a energia eletrica consumida, integral de P dt. Como
    # E_dot = -P, a energia consumida e E inicial menos E final; com E inicial
    # fixo, minimizar o consumo equivale a maximizar E final.
    phase.add_objective("E", loc="final", ref=-ac["initial_energy_e0"])

    # Saidas adicionais do ODE (sustentacao, arrasto e empuxo), na timeseries
    # so para inspecao e para os graficos de src/run.py. Nao entram em nenhuma
    # restricao nem no objetivo.
    phase.add_timeseries_output(["L", "D", "T", "CD"])

    # Condicao de observacao, restricao de ponto interior. Ver a nota no topo
    # do ficheiro sobre o no de meio de fase e a alternativa multi-fase.
    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    prob.model.add_constraint(
        f"{phase_path}.timeseries.x",
        indices=[mid_idx],
        flat_indices=True,
        equals=sc["radius_r"],
        units="m",
        ref=sc["radius_r"],
    )
    prob.model.add_constraint(
        f"{phase_path}.timeseries.h",
        indices=[mid_idx],
        flat_indices=True,
        upper=sc["observation_altitude_h_obs"],
        units="m",
        ref=max(sc["altitude_h_loiter"], 1.0),
    )

    return prob, phase


def set_initial_guess(
    prob: om.Problem,
    phase: dm.Phase,
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
) -> None:
    """Define uma estimativa inicial simples, ida e volta em linha reta, para arrancar o otimizador."""
    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)

    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    traj_phase = phase

    t_nominal = 2.0 * sc["radius_r"] / sc["speed_v_loiter"]
    prob.set_val(f"{phase_path}.t_initial", 0.0)
    prob.set_val(f"{phase_path}.t_duration", t_nominal)

    # CL de voo nivelado equilibrado a velocidade de loiter, usado como
    # estimativa inicial constante do controlo CL.
    cl_level = (2.0 * ac["mass"] * GRAVITY) / (ac["air_density"] * sc["speed_v_loiter"] ** 2 * ac["wing_area"])
    cl_level = float(np.clip(cl_level, ac["cl_min"], ac["cl_max"]))

    h_obs_guess = min(sc["observation_altitude_h_obs"], sc["altitude_h_loiter"])

    # Estimativa inicial em cinco pontos, para dar uma forma triangular
    # plausivel ao angulo de trajetoria: descida ate ao ponto de observacao e
    # subida de regresso ao loiter. Com gamma nulo em toda a excursao a
    # estimativa seria dinamicamente inconsistente com a descida e a subida
    # estimadas em h e x, e dificultaria a convergencia do otimizador.
    xs_five_points = [0.0, 0.25, 0.5, 0.75, 1.0]
    gamma_descent = float(np.arctan2(h_obs_guess - sc["altitude_h_loiter"], sc["radius_r"]))
    gamma_climb = float(np.arctan2(sc["altitude_h_loiter"] - h_obs_guess, sc["radius_r"]))
    gamma_descent = float(np.clip(gamma_descent, ac["gamma_min"], ac["gamma_max"]))
    gamma_climb = float(np.clip(gamma_climb, ac["gamma_min"], ac["gamma_max"]))

    prob.set_val(
        f"{phase_path}.states:x",
        traj_phase.interp(
            "x",
            xs=xs_five_points,
            ys=[
                0.0,
                0.5 * sc["radius_r"],
                sc["radius_r"],
                1.5 * sc["radius_r"],
                2.0 * sc["radius_r"],
            ],
        ),
    )
    prob.set_val(
        f"{phase_path}.states:h",
        traj_phase.interp(
            "h",
            xs=xs_five_points,
            ys=[
                sc["altitude_h_loiter"],
                0.5 * (sc["altitude_h_loiter"] + h_obs_guess),
                h_obs_guess,
                0.5 * (sc["altitude_h_loiter"] + h_obs_guess),
                sc["altitude_h_loiter"],
            ],
        ),
    )
    prob.set_val(
        f"{phase_path}.states:v",
        traj_phase.interp("v", ys=[sc["speed_v_loiter"], sc["speed_v_loiter"]]),
    )
    prob.set_val(
        f"{phase_path}.states:gamma",
        traj_phase.interp(
            "gamma",
            xs=xs_five_points,
            ys=[0.0, gamma_descent, 0.0, gamma_climb, 0.0],
        ),
    )
    prob.set_val(
        f"{phase_path}.states:E",
        traj_phase.interp(
            "E",
            xs=[0.0, 0.5, 1.0],
            ys=[
                ac["initial_energy_e0"],
                0.85 * ac["initial_energy_e0"],
                0.7 * ac["initial_energy_e0"],
            ],
        ),
    )
    prob.set_val(f"{phase_path}.controls:CL", traj_phase.interp("CL", ys=[cl_level, cl_level]))
    prob.set_val(
        f"{phase_path}.controls:P",
        traj_phase.interp("P", ys=[0.5 * ac["power_max"], 0.5 * ac["power_max"]]),
    )

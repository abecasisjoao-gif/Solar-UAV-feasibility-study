"""Fase tres: loiter tridimensional com pranchamento assimetrico para o sol.

E a otimizacao central do estudo de viabilidade. Estende a Fase dois com o
angulo de pranchamento phi livre ao longo de uma volta de loiter, para que o
painel solar, montado na asa, se incline mais e fique mais tempo virado para
o sol. O ganho solar e pesado contra o custo de propulsao do pranchamento,
que sobe com o fator de carga e o arrasto induzido, ver a nota de cabecalho
de src/ode/loiter_ode_3d.py.

Uma orbita fechada, um instante do dia representativo:

A Fase dois otimiza um dia inteiro de vinte e quatro horas. A Fase tres
otimiza uma unica volta de loiter, com o sol numa posicao fixa, um instante
do dia representativo escolhido pelo chamador, ver t_solar_hours abaixo. Uma
volta demora segundos a poucos minutos, muito menos do que o necessario para
o sol mudar de posicao de forma apreciavel, por isso tratar o sol como fixo
e uma aproximacao razoavel. Otimizar o dia inteiro, com o perfil de
pranchamento a variar tambem com o sol, fica como extensao futura.

Duracao da volta fixa, o custo de virar ja esta pago:

O horizonte e uma volta completa e a sua duracao fica FIXA, igual ao periodo
nominal de uma volta ao raio e a velocidade de loiter do cenario,
2 pi R / v_loiter, com R vindo de loiter.radius_r_loiter, ver
_fixed_duration_s abaixo. Nao e variavel de projeto. Isto e essencial: com a
duracao livre, o otimizador encontra um atalho sem relacao com o pranchamento
assimetrico, que e alongar a volta inteira. Uma volta mais longa e mais lenta
acumula sempre mais energia liquida, sem qualquer forma inteligente do perfil
de phi. Fixar a duracao traduz o principio de que o custo de virar ja esta
parcialmente pago, porque o drone tem de pranchar para fazer as voltas de
vigilancia. O que se otimiza e o incremento: a aeronave completa a mesma
volta, no mesmo tempo, quer na orbita de referencia quer na de pranchamento
otimo, ver abaixo. O tempo do Dymos, em segundos, integra a cinematica
horizontal (x, y e o rumo psi) e a energia da bateria E. A posicao do sol,
t_solar_hours, e a altura de loiter, h, entram como parametros fixos. Ao
contrario da Fase dois, "t" nao e ligado ao tempo da fase: aqui o tempo do
Dymos mede a duracao da volta e nao a hora do dia, ver phase.add_parameter
abaixo.

Fecho da orbita: x e y finais regressam aos valores iniciais, por uma ligacao
de periodicidade da fase para ela propria (traj.link_phases) em vez de um
valor numerico fixo, e o rumo psi varre exatamente duas vezes pi, uma volta
completa, por restricao de fronteira explicita. O ponto de partida em x e y
fica livre, so o fecho importa, ver a nota abaixo sobre a zona de vigilancia.
O angulo de trajetoria gamma e aproximadamente zero (voo nivelado), ver a
nota de cabecalho de src/ode/loiter_ode_3d.py.

Orbita de forma livre dentro de uma zona de vigilancia, centrada na origem e
nao no ponto de partida:

x e y nao ficam presos a nenhum raio constante nem a outra restricao de
forma. Alem do fecho da orbita, a unica restricao geometrica e uma restricao
de trajeto de zona, ZoneDistanceComp em src/ode/loiter_ode_3d.py: a distancia
ao centro da zona, x ao quadrado mais y ao quadrado, tem de ficar dentro do
circulo de raio loiter.radius_r_loiter do cenario, o mesmo raio que da a
duracao fixa da volta, ver _fixed_duration_s abaixo. x(0) e y(0) tem de ficar
livres, nao fixos a zero. Fixar o ponto de partida ao centro da zona
obrigaria o DIAMETRO inteiro da orbita fechada a caber dentro do raio da
zona, em vez do seu proprio raio em torno de um centro que o otimizador
posiciona livremente. Isso e quase duas vezes mais restritivo do que se
pretende e causava inviabilidade numerica severa no IPOPT junto ao raio de
zona exato. Dentro do circulo o otimizador pode apertar a curva no arco
virado ao sol, pranchando com forca, e alargar no arco de regresso. Se o
beneficio do pranchamento assimetrico existir, e esta liberdade de forma que
o revela: numa orbita presa a um raio fixo o pranchamento fica amarrado a
tan(phi) = v ao quadrado sobre g vezes o raio, sem margem para se moldar ao
sol.

Envelope do angulo de pranchamento:

phi fica limitado entre zero (voo momentaneamente reto dentro da volta) e um
maximo derivado do fator de carga maximo estrutural da aeronave,
n_max = 1 / cos(phi_max), o mesmo campo flight_envelope.load_factor_max_n que
a Fase um usa. O envelope de coeficiente de sustentacao, entre cl_min e
cl_max, entra como restricao de trajeto sobre o CL de volta calculado por
BankedFlightCLComp, como na Fase dois. Tipicamente e este envelope, e nao o
fator de carga estrutural, que acaba por limitar o pranchamento util a uma
dada velocidade.

Estado de energia unico, sem o teto de bateria a interferir:

A Fase dois precisa de dois estados de energia para o objetivo nao saturar ao
longo de um dia, ver a nota de cabecalho de src/phases/phase2_loiter_solar.py.
Aqui o horizonte e uma unica volta, com variacao de energia pequena face a
capacidade da bateria. A energia inicial fixa-se a meio da capacidade, longe
da reserva minima e do teto de carga suave de LoiterEnergyComp, para que
nenhum dos dois limites influencie a medicao do ganho. Este deve refletir so
a fisica de sustentacao, arrasto e irradiancia, e nao efeitos de saturacao da
bateria. O objetivo e maximizar o valor final do unico estado E; com o
inicial fixo, equivale a maximizar a energia liquida recolhida na volta.

Referencia de comparacao, o loiter de pranchamento minimo, presa a MESMA
duracao fixa da orbita otimizada e nao a um raio livre:

O ganho do pranchamento mede-se contra uma volta de referencia com phi e v
constantes ao longo da volta, o pranchamento minimo necessario para fechar a
orbita na mesma duracao fixa, ver reference_loiter_result. O raio nominal do
loiter de vigilancia, loiter.radius_r_loiter (campo de cenario distinto de
excursion.radius_r, que fica por preencher), serve apenas para derivar essa
duracao atraves da velocidade de loiter do cenario, ver _fixed_duration_s.
Nao e restricao geometrica direta da orbita otimizada, que fecha em duracao e
nao em raio. Um raio realisticamente apertado para uma volta de vigilancia,
tipicamente umas poucas centenas de metros, da um pranchamento de referencia
de poucos graus, com folga acima e abaixo para o perfil otimo se moldar. Um
raio muito maior, como o de excursion.radius_r, deixaria o pranchamento de
referencia demasiado perto de zero, sem margem de manobra.

A velocidade de referencia nao fica presa a loiter.speed_v_loiter do cenario.
Escolhe-se por uma busca escalar dentro do envelope de velocidade, a que
maximiza a energia liquida desta volta de pranchamento minimo constante, com
o pranchamento sempre reajustado para continuar a fechar a orbita nessa
duracao, tan(phi) = 2 pi v / (g T). Isto e essencial. Se o pranchamento de
referencia mantivesse um raio de loiter fixo em vez da duracao, obedeceria a
uma relacao phi-v diferente da orbita otimizada, que so fecha em duracao. A
orbita otimizada exploraria entao uma combinacao phi-v mais economica so por
causa dessa liberdade extra, e nao por pranchamento assimetrico para o sol, e
o "ganho" reportado sairia quase identico a sol baixo e a sol alto. Com as
duas voltas amarradas a mesma relacao duracao-fixa entre phi e v, o unico
grau de liberdade genuino que resta a orbita otimizada e a FORMA do perfil
de phi e v ao longo da volta: nao a duracao, nem o raio, nem a velocidade
media. E exatamente isso que a Fase tres quer medir. O limite superior da
busca fica em min(v_max, loiter.speed_v_loiter) e nao so v_max do envelope de
voo, ver a nota de reference_loiter_result: o raio geometrico da volta de
referencia, um circulo verdadeiro porque phi e v sao constantes, e
r = v * radius_r_loiter / speed_v_loiter. Uma velocidade acima de
speed_v_loiter desenharia um circulo maior do que o raio da zona de
vigilancia, uma volta de referencia geometrica e fisicamente inadmissivel
para o problema que se quer comparar.

reference_loiter_result escolhe phi_ref e v_ref por integracao trapezoidal
fina ao longo do rumo psi, sem otimizacao de trajetoria, uma busca rapida e
independente de qualquer driver. Nao aplica o teto suave da bateria, pela
mesma razao do estado unico de energia: a volta e curta e a energia inicial
fica deliberadamente longe do teto.

Referencia e otimizada em pe de igualdade, a mesma malha para as duas:

O erro de discretizacao da transcricao Radau, igual em toda a Fase tres, e
pequeno mas nao nulo. A energia liquida de uma volta inteira e grande,
tipicamente milhares de joules, e o ganho do pranchamento e uma fracao
pequena dela. Comparar a energia otimizada, calculada nesta malha de
colocacao grosseira, com a de reference_loiter_result, calculada por
integracao trapezoidal fina e quase exata, mistura dois erros de
discretizacao de ordens de grandeza muito diferentes. A diferenca fica
dominada por esse erro e nao pela fisica do pranchamento assimetrico, e o
ganho pode sair com sinal trocado, ou maior numas malhas do que noutras, sem
relacao com a fisica. solve_reference_on_mesh corrige isto: resolve a mesma
volta de referencia, com phi_ref e v_ref fixos como parametros do Dymos em
vez de controlos livres, com a MESMA transcricao Radau, o mesmo num_segments
e transcription_order, e o mesmo ODE Loiter3DODE da orbita otimizada. E uma
resolucao de viabilidade e nao uma otimizacao, porque com phi e v fixos so os
valores de estado ficam por resolver. build_phase3_problem substitui o
net_energy_j analitico de reference_loiter_result por este valor na mesma
malha antes de o devolver ao chamador, e guarda o analitico em
net_energy_j_analytic so como registo. So assim a diferenca entre a energia
otimizada e a de referencia mede fisica do pranchamento assimetrico e nao a
diferenca de erro de discretizacao entre duas malhas.

O otimizador nunca pior do que a referencia, por construcao e por
verificacao:

A volta de referencia, resolvida na mesma malha por solve_reference_on_mesh,
e um ponto admissivel do problema de otimizacao completo: satisfaz exatamente
as mesmas restricoes de fronteira, de trajeto, CL e zona, e os mesmos defeitos
de colocacao da orbita otimizada, com phi e v fixos ao valor constante em vez
de livres. A estimativa inicial da orbita otimizada, ver set_initial_guess,
arranca exatamente dessa referencia: phi e v constantes a phi_ref e v_ref, e
x, y, psi e E nos valores ja resolvidos nessa malha. Semear em vez disso um
perfil de pranchamento assimetrico deliberado, para ajudar o otimizador a
escapar da solucao simetrica trivial, pode levar o IPOPT a um otimo local
genuino pior do que a propria referencia, uma violacao que
assert_optimized_not_worse_than_reference detetaria, ver a nota de
set_initial_guess. Arrancar da referencia, ja viavel e com energia liquida
igual a dela por construcao, deixa ao otimizador local so a opcao de melhorar
ou ficar igual. Mesmo assim a garantia nao fica so por construcao, porque um
otimizador local nao promete nunca piorar so por partir de um ponto viavel.
bank_gain_j chama assert_optimized_not_worse_than_reference depois de o
driver correr. A verificacao tem uma tolerancia pequena relativa a energia de
referencia e levanta um erro claro se a energia otimizada ficar abaixo da
referencia para alem dela, porque nesse caso a comparacao ou o otimizador
estao inconsistentes e o ganho reportado nao vale nada.

Driver trocavel: build_phase3_problem nao define o driver. O chamador,
tipicamente src/run.py ou os testes, atribui prob.driver depois de construir
o problema, como nas Fases um e dois, ver build_driver em src/run.py.
solve_reference_on_mesh e uma excecao deliberada: usa sempre o SLSQP do SciPy,
disponivel sem dependencias extra, porque e so uma resolucao de viabilidade,
independente do driver que o chamador escolhe para o problema otimizado.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import dymos as dm
from scipy.optimize import minimize_scalar

from src.io import params
from src.ode.loiter_ode_3d import Loiter3DODE
from src.physics import solar

TRAJECTORY_NAME = "traj"
PHASE_NAME = "loiter3d"

GRAVITY = 9.80665


def _aircraft_constants(aircraft_params: dict, aircraft_name: str = "") -> dict:
    """Extrai as constantes fisicas da aeronave necessarias a Fase tres."""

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
        "load_factor_max_n": rv("flight_envelope.load_factor_max_n"),
        "initial_energy_e0": rv("battery.initial_energy_e0"),
        "reserve_energy_e_res": rv("battery.reserve_energy_e_res"),
        "battery_capacity_energy": rv("battery.capacity_energy") * 3600.0,
        "panel_area": rv("solar.panel_area"),
        "harvest_efficiency": solar.effective_harvest_efficiency(aircraft_params, aircraft_name=aircraft_name),
    }


def _scenario_constants(scenario_params: dict) -> dict:
    """Extrai os parametros de cenario necessarios a Fase tres."""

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
        # Raio nominal do loiter de vigilancia, distinto de
        # excursion.radius_r, usado so para derivar a duracao fixa da
        # volta, ver _fixed_duration_s.
        "radius_r_loiter": rv("loiter.radius_r_loiter"),
    }


def _bank_angle_max(ac: dict) -> float:
    """Angulo de pranchamento maximo, em radianos, do fator de carga maximo estrutural.

    n_max = 1 / cos(phi_max). O minimo e zero, voo momentaneamente reto
    dentro da volta, ver a nota de cabecalho do modulo.
    """
    return float(np.arccos(1.0 / ac["load_factor_max_n"]))


def _fixed_duration_s(sc: dict) -> float:
    """Duracao fixa da volta, periodo nominal do loiter ao raio e a velocidade do cenario, 2 pi R / v.

    Uma grandeza simples e literal do cenario, independente de qualquer
    otimizacao. Tanto a volta de referencia como a orbita de pranchamento
    otimo tem de fechar dentro desta mesma duracao, ver a nota de
    cabecalho do modulo.
    """
    return 2.0 * np.pi * sc["radius_r_loiter"] / sc["speed_v_loiter"]


def _bank_angle_for_closure(v: float, duration_s: float) -> float:
    """Angulo de pranchamento constante que fecha exatamente uma volta na duracao fixa, a velocidade v.

    tan(phi) = 2 pi v / (g T), a relacao de uma volta coordenada a
    velocidade e pranchamento constantes que fecha exatamente em T, ver a
    nota de cabecalho do modulo sobre a duracao fixa em vez do raio.
    """
    return float(np.arctan(2.0 * np.pi * v / (GRAVITY * duration_s)))


def _reference_cl(ac: dict, v: float, duration_s: float) -> float:
    """CL da volta de referencia a velocidade v, com o pranchamento que fecha a volta em duration_s.

    CL = 2 m g / (rho S v^2 cos(phi)), phi de _bank_angle_for_closure.
    Usado para restringir a procura de v_ref ao subintervalo onde o CL
    respeita o envelope cl_min a cl_max, ver reference_loiter_result.
    """
    phi = _bank_angle_for_closure(v, duration_s)
    return 2.0 * ac["mass"] * GRAVITY / (ac["air_density"] * ac["wing_area"] * v**2 * np.cos(phi))


def _cl_feasible_v_bounds(ac: dict, duration_s: float, v_min: float, v_max: float, n_scan: int = 2000) -> tuple[float, float]:
    """Subintervalo de [v_min, v_max] onde o CL da volta de referencia fica dentro de cl_min e cl_max.

    Uma varredura fina, CL(v) e uma funcao suave de v aqui, tipicamente
    decrescente porque o efeito de v ao quadrado no denominador domina o
    aumento do pranchamento de fecho com v, ver _bank_angle_for_closure,
    mas a varredura nao assume monotonia, so devolve o maior subintervalo
    contiguo a volta do maximo de energia liquida que fica dentro do
    envelope de CL, ver reference_loiter_result. Levanta ValueError se
    nenhum v no intervalo for admissivel.
    """
    v_scan = np.linspace(v_min, v_max, n_scan)
    cl_scan = np.array([_reference_cl(ac, float(v), duration_s) for v in v_scan])
    feasible = (cl_scan >= ac["cl_min"]) & (cl_scan <= ac["cl_max"])
    if not np.any(feasible):
        raise ValueError(
            "Nenhuma velocidade dentro do envelope de voo e do raio da zona de vigilancia produz "
            "uma volta de referencia com CL dentro do envelope cl_min a cl_max, ver a nota de "
            "cabecalho de reference_loiter_result"
        )
    feasible_indices = np.where(feasible)[0]
    return float(v_scan[feasible_indices[0]]), float(v_scan[feasible_indices[-1]])


def _power_profile(
    ac: dict,
    sc: dict,
    day_of_year: int,
    t_solar_hours: float,
    phi: np.ndarray | float,
    v: np.ndarray | float,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Potencia solar, potencia de saida e potencia liquida ao longo de um perfil de phi, v e psi.

    phi e v podem ser escalares, radiodifundidos ao longo de psi, ou vetores
    da forma de psi. A funcao serve a volta de referencia de pranchamento
    constante, _constant_bank_profile, e o perfil de estado da resolucao de
    viabilidade na mesma malha, _constant_bank_state_profile, e assim a cadeia
    de potencia solar e de propulsao fica num so sitio.
    """
    latitude_rad = np.radians(sc["latitude"])
    declination = solar.solar_declination(day_of_year)
    sin_h0 = float(solar.solar_elevation_sin(t_solar_hours, latitude_rad, declination))
    sun_vector = solar.sun_vector_earth_frame(t_solar_hours, latitude_rad, declination)

    normal = solar.panel_normal_vector(phi, psi)
    cos_incidence = np.clip(np.sum(normal * sun_vector, axis=-1), 0.0, None)

    if sin_h0 > 0.0:
        B0c = solar.clear_sky_beam_normal(day_of_year, sin_h0, sc["altitude_h_loiter"], sc["linke_turbidity_tlk"])
        Dhc = solar.clear_sky_diffuse_horizontal(day_of_year, sin_h0, sc["linke_turbidity_tlk"])
        Dtc = solar.clear_sky_diffuse_tilted(Dhc, normal[..., 2])
        G = (B0c * cos_incidence + Dtc) * sc["clearness_index_kc"]
    else:
        G = np.zeros_like(psi, dtype=float)
    P_solar = ac["harvest_efficiency"] * ac["panel_area"] * G

    CL = 2.0 * ac["mass"] * GRAVITY / (ac["air_density"] * ac["wing_area"] * v**2 * np.cos(phi))
    CD = ac["cd0"] + ac["induced_drag_factor_k"] * CL**2
    D = 0.5 * ac["air_density"] * v**2 * ac["wing_area"] * CD
    P_out = D * v / ac["propulsive_efficiency"] + sc["constant_load_power"]

    return P_solar, P_out, P_solar - P_out


def _constant_bank_profile(
    ac: dict, sc: dict, day_of_year: int, t_solar_hours: float, v: float, duration_s: float, n_points: int
) -> dict:
    """Perfis phi constante, psi, tempo e potencias de uma volta de pranchamento e velocidade constantes.

    phi vem de _bank_angle_for_closure, o pranchamento que fecha
    exatamente a volta em duration_s a velocidade v, ver a nota de
    cabecalho do modulo. Devolve os perfis completos, reutilizados tanto
    pela busca escalar da velocidade de referencia, _constant_bank_net_energy,
    como pela estimativa inicial da resolucao de viabilidade na mesma
    malha, _constant_bank_state_profile.
    """
    phi = _bank_angle_for_closure(v, duration_s)
    psi_sweep = np.linspace(0.0, 2.0 * np.pi, n_points)
    t_sweep = psi_sweep / (2.0 * np.pi) * duration_s

    P_solar, P_out, P_net = _power_profile(ac, sc, day_of_year, t_solar_hours, phi, v, psi_sweep)
    CL = 2.0 * ac["mass"] * GRAVITY / (ac["air_density"] * ac["wing_area"] * v**2 * np.cos(phi))

    latitude_rad = np.radians(sc["latitude"])
    declination = solar.solar_declination(day_of_year)
    sin_h0 = float(solar.solar_elevation_sin(t_solar_hours, latitude_rad, declination))

    return {
        "phi_rad": phi,
        "v": v,
        "duration_s": duration_s,
        "psi": psi_sweep,
        "t": t_sweep,
        "CL": float(CL),
        "P_solar_w": P_solar,
        "P_out_w": float(np.asarray(P_out)),
        "P_net_w": P_net,
        "solar_elevation_rad": float(np.arcsin(np.clip(sin_h0, -1.0, 1.0))),
    }


def _constant_bank_net_energy(
    ac: dict, sc: dict, day_of_year: int, t_solar_hours: float, v: float, duration_s: float, n_points: int
) -> dict:
    """Volta de pranchamento e velocidade constantes que fecha em duration_s, ver reference_loiter_result.

    Integracao trapezoidal fina, n_points tipicamente 361, muito mais fina do
    que a malha de colocacao Radau da orbita otimizada. Serve so para a busca
    escalar da velocidade de referencia em reference_loiter_result, a escolha
    de qual volta de pranchamento constante e a referencia. A energia liquida
    usada na comparacao do ganho vem depois de solve_reference_on_mesh, na
    mesma malha da orbita otimizada, ver a nota de cabecalho do modulo.
    """
    profile = _constant_bank_profile(ac, sc, day_of_year, t_solar_hours, v, duration_s, n_points)
    net_energy_j = float(np.trapezoid(profile["P_net_w"], profile["t"]))

    return {
        "phi_rad": profile["phi_rad"],
        "v": profile["v"],
        "duration_s": duration_s,
        "CL": profile["CL"],
        "P_out_w": profile["P_out_w"],
        "mean_P_solar_w": float(np.mean(profile["P_solar_w"])),
        "net_energy_j": net_energy_j,
        "solar_elevation_rad": profile["solar_elevation_rad"],
    }


def reference_loiter_result(
    ac: dict, sc: dict, day_of_year: int, t_solar_hours: float, duration_s: float, n_points: int = 361
) -> dict:
    """Escolhe phi_ref e v_ref, o pranchamento minimo constante que fecha na mesma duracao fixa da otimizada.

    A velocidade de referencia vem de uma busca escalar dentro do envelope de
    velocidade: a que maximiza a energia liquida desta volta de pranchamento
    constante, com o pranchamento sempre reajustado para fechar a orbita em
    duration_s. Ver a nota de cabecalho do modulo sobre porque isto tem de
    estar amarrado a duracao e nao ao raio do cenario.

    O limite superior da busca e min(v_max, speed_v_loiter) e nao so v_max.
    Numa volta coordenada a taxa de guinada fica sempre presa a
    psi_dot = 2 pi / duration_s, independente de phi e v, ver
    _bank_angle_for_closure. Por isso o raio geometrico da volta de referencia
    e sempre r = v * duration_s / (2 pi) = v * radius_r_loiter / speed_v_loiter,
    ver _fixed_duration_s. Para o circulo completo caber na zona de vigilancia
    de raio radius_r_loiter, tem de ser r menor ou igual a radius_r_loiter, ou
    seja v menor ou igual a speed_v_loiter. Sem este limite a busca podia
    escolher uma velocidade acima de speed_v_loiter cujo raio excedesse o da
    zona. A referencia seria entao inadmissivel para o problema de otimizacao,
    ver solve_reference_on_mesh, que a usa como ponto de partida admissivel.

    A energia liquida devolvida aqui, por integracao trapezoidal fina, serve so
    para escolher phi_ref e v_ref. A energia usada na comparacao do ganho vem
    de solve_reference_on_mesh, calculada na mesma malha, quadratura e ODE da
    orbita otimizada, ver a nota de cabecalho do modulo.

    A busca fica tambem restringida ao subintervalo de v onde o CL da volta de
    referencia respeita cl_min e cl_max, ver _cl_feasible_v_bounds. Sem isto,
    o pranchamento e a velocidade de referencia podiam ficar tao perto do
    limite do envelope de voo que o CL saia ligeiramente fora do envelope de
    sustentacao, e a volta ficava inadmissivel para solve_reference_on_mesh,
    que impoe esse envelope de CL como restricao de trajeto.
    """
    v_upper_bound = min(ac["v_max"], sc["speed_v_loiter"])
    if ac["v_min"] > v_upper_bound:
        raise ValueError(
            "v_min do envelope de voo excede min(v_max, loiter.speed_v_loiter): nenhuma "
            "velocidade de referencia cabe simultaneamente no envelope de voo e no raio da "
            "zona de vigilancia, ver a nota de cabecalho de reference_loiter_result"
        )
    v_lo, v_hi = _cl_feasible_v_bounds(ac, duration_s, ac["v_min"], v_upper_bound)
    result = minimize_scalar(
        lambda v: -_constant_bank_net_energy(ac, sc, day_of_year, t_solar_hours, float(v), duration_s, n_points)[
            "net_energy_j"
        ],
        bounds=(v_lo, v_hi),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return _constant_bank_net_energy(ac, sc, day_of_year, t_solar_hours, float(result.x), duration_s, n_points)


def _constant_bank_state_profile(
    ac: dict,
    sc: dict,
    day_of_year: int,
    t_solar_hours: float,
    phi: float,
    v: float,
    duration_s: float,
    e_initial: float,
    n_points: int = 41,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perfil de estado x, y, psi, E de uma volta de pranchamento e velocidade constantes, por integracao trapezoidal.

    Devolve xs_fraction, a fracao de tempo de 0 a 1 usada por
    phase.interp, e os perfis x, y, psi, E correspondentes. Serve de
    estimativa inicial da resolucao de viabilidade na mesma malha, ver
    solve_reference_on_mesh. Nao precisa de ser exata, so razoavel para a
    resolucao convergir depressa; os valores finais ficam fixados pelos
    defeitos de colocacao do Dymos.
    """
    xs_fraction = np.linspace(0.0, 1.0, n_points)
    psi_profile = xs_fraction * 2.0 * np.pi
    t_sweep = xs_fraction * duration_s

    vx = v * np.cos(psi_profile)
    vy = v * np.sin(psi_profile)
    x_profile = np.concatenate(([0.0], np.cumsum(0.5 * (vx[1:] + vx[:-1]) * np.diff(t_sweep))))
    y_profile = np.concatenate(([0.0], np.cumsum(0.5 * (vy[1:] + vy[:-1]) * np.diff(t_sweep))))
    # Recentra na media: x(0) e y(0) ficam livres, nao fixos a zero, ver a
    # nota de cabecalho do modulo sobre a zona de vigilancia centrada na
    # origem, nao no ponto de partida.
    x_profile = x_profile - np.mean(x_profile)
    y_profile = y_profile - np.mean(y_profile)

    _, _, P_net = _power_profile(ac, sc, day_of_year, t_solar_hours, phi, v, psi_profile)
    E_margin = np.concatenate(([0.0], np.cumsum(0.5 * (P_net[1:] + P_net[:-1]) * np.diff(t_sweep))))
    E_profile = e_initial + E_margin

    return xs_fraction, x_profile, y_profile, psi_profile, E_profile


def _build_phase3_trajectory(
    ac: dict,
    sc: dict,
    day_of_year: int,
    t_solar_hours: float,
    duration_s: float,
    num_segments: int,
    transcription_order: int,
    include_psi_closure_constraint: bool = True,
) -> tuple[om.Problem, dm.Phase, dm.Trajectory]:
    """Monta o problema Dymos comum a orbita otimizada e a volta de referencia na mesma malha.

    Estados, condicoes de fronteira, restricoes de trajeto e parametros fixos
    h e t sao identicos nas duas: mesmo ODE, mesma transcricao Radau, mesmo
    num_segments e transcription_order. So assim a diferenca de energia
    liquida entre elas mede fisica e nao erro de discretizacao. O chamador
    acrescenta phi e v, livres como controlos para a orbita otimizada em
    build_phase3_problem e fixos como parametros para a volta de referencia
    em solve_reference_on_mesh, e o objetivo. O ref do objetivo depende da
    energia de referencia, que so se conhece depois de cada chamador decidir
    phi e v.

    include_psi_closure_constraint controla a restricao de fronteira
    psi(final) = 2 pi. Na orbita otimizada, com phi e v livres, esta restricao
    forca a volta a fechar e e imprescindivel. Na volta de referencia, phi e v
    estao fixos a valores escolhidos para fechar a volta em duration_s, ver
    _bank_angle_for_closure. A taxa de psi e constante e psi(0) esta fixo, por
    isso os defeitos de colocacao de psi ja implicam psi(final) = 2 pi. A
    restricao de fronteira fica redundante, linearmente dependente dos
    defeitos, e como phi e v deixam de ser variaveis de projeto o sistema fica
    com mais restricoes de igualdade do que variaveis independentes. O SLSQP
    falha entao com "More equality constraints than independent variables".
    Por isso solve_reference_on_mesh passa False, ver a nota dessa funcao.
    """
    battery_capacity_j = ac["battery_capacity_energy"]

    transcription = dm.Radau(num_segments=num_segments, order=transcription_order, compressed=True)
    phase = dm.Phase(
        ode_class=Loiter3DODE,
        transcription=transcription,
        ode_init_kwargs={
            "mass": ac["mass"],
            "wing_area": ac["wing_area"],
            "cd0": ac["cd0"],
            "induced_drag_factor_k": ac["induced_drag_factor_k"],
            "air_density": ac["air_density"],
            "propulsive_efficiency": ac["propulsive_efficiency"],
            "system_load_power": sc["constant_load_power"],
            "battery_capacity_energy": battery_capacity_j,
            "panel_area": ac["panel_area"],
            "harvest_efficiency": ac["harvest_efficiency"],
            "day_of_year": day_of_year,
            "latitude": sc["latitude"],
            "linke_turbidity": sc["linke_turbidity_tlk"],
            "clearness_index": sc["clearness_index_kc"],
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

    # Duracao fixa, ver _fixed_duration_s e a nota de cabecalho do modulo.
    # "t", a hora solar local, nao e ligado ao tempo da fase, ver
    # phase.add_parameter abaixo.
    phase.set_time_options(fix_initial=True, fix_duration=True, units="s")

    radius_ref_m = max(sc["radius_r_loiter"], 1.0)
    # x e y NAO ficam presos a um valor inicial fixo. O ponto de partida da
    # volta e livre e so o FECHO importa, com x e y finais iguais aos iniciais,
    # ver a ligacao de periodicidade abaixo. Fixar x(0) = y(0) = 0 amarraria o
    # ponto de partida ao centro da zona de vigilancia (x ao quadrado mais y ao
    # quadrado), o que para uma orbita fechada forca o DIAMETRO a caber dentro
    # do raio da zona, em vez do raio proprio em torno de um centro livre. E
    # quase duas vezes mais restritivo do que se pretende e causa a dificuldade
    # numerica do IPOPT junto ao raio de zona exato.
    phase.add_state("x", fix_initial=False, fix_final=False, rate_source="x_dot", units="m", ref=radius_ref_m)
    phase.add_state("y", fix_initial=False, fix_final=False, rate_source="y_dot", units="m", ref=radius_ref_m)
    phase.add_state("psi", fix_initial=True, fix_final=False, rate_source="psi_dot", units="rad")
    phase.add_state(
        "E",
        fix_initial=True,
        fix_final=False,
        rate_source="E_dot",
        units="J",
        lower=ac["reserve_energy_e_res"],
        ref=battery_capacity_j,
    )

    # Fecho da orbita: x e y finais iguais aos iniciais, por ligacao de
    # periodicidade da fase para ela propria e nao por um valor numerico fixo,
    # ver a nota acima. O rumo psi comeca em zero, uma referencia de
    # orientacao arbitraria e inofensiva, sem relacao com a posicao, e varre
    # exatamente uma volta completa ate ao fim.
    traj.link_phases([PHASE_NAME, PHASE_NAME], vars=["x", "y"], locs=("final", "initial"))
    if include_psi_closure_constraint:
        phase.add_boundary_constraint("psi", loc="final", equals=2.0 * np.pi, units="rad")

    # Posicao do sol e altura de loiter, parametros de cenario fixos, ver
    # a nota de cabecalho do modulo.
    phase.add_parameter("h", opt=False, val=sc["altitude_h_loiter"], units="m", targets=["h"])
    phase.add_parameter("t", opt=False, val=t_solar_hours, units="h", targets=["t"])

    # Envelope de coeficiente de sustentacao da volta, restricao de trajeto
    # sobre o CL calculado por BankedFlightCLComp, como na Fase dois. Aplica-se
    # tambem a volta de referencia: se o pranchamento minimo constante nao
    # respeitar este envelope, a resolucao de viabilidade em
    # solve_reference_on_mesh falha de forma clara em vez de reportar em
    # silencio uma referencia inadmissivel.
    phase.add_path_constraint("CL", lower=ac["cl_min"], upper=ac["cl_max"])

    # Restricao de trajeto de zona: a aeronave fica dentro do circulo de raio
    # loiter.radius_r_loiter, mas a forma da orbita la dentro e livre, sem raio
    # constante, ver ZoneDistanceComp em src/ode/loiter_ode_3d.py e a nota de
    # cabecalho do modulo. O quadrado da distancia evita a derivada singular
    # da raiz quadrada na origem, onde a orbita comeca e acaba.
    zone_radius_sq_m2 = sc["radius_r_loiter"] ** 2
    phase.add_path_constraint("radius_sq", upper=zone_radius_sq_m2, units="m**2", ref=zone_radius_sq_m2)

    phase.add_timeseries_output(
        ["P_solar", "P_out", "P_net", "solar_irradiance", "solar_elevation", "L", "D", "CL", "load_factor", "radius_sq"]
    )

    return prob, phase, traj


def solve_reference_on_mesh(
    ac: dict,
    sc: dict,
    day_of_year: int,
    t_solar_hours: float,
    duration_s: float,
    reference: dict,
    num_segments: int,
    transcription_order: int,
) -> dict:
    """Resolve a volta de referencia na MESMA malha, quadratura e ODE da orbita otimizada.

    reference_loiter_result escolhe phi_ref e v_ref por integracao trapezoidal
    fina, uma malha muito mais fina do que a da orbita otimizada. Usar essa
    energia quase exata na comparacao do ganho poria lado a lado duas energias
    com erros de discretizacao de ordens de grandeza diferentes, e a diferenca
    seria dominada pelo erro e nao pela fisica. Esta funcao recalcula a energia
    liquida da mesma volta, com phi e v fixos a phi_ref e v_ref, discretizada
    com a mesma transcricao Radau, o mesmo num_segments e transcription_order
    do problema otimizado, montada por _build_phase3_trajectory. Assim os dois
    erros de discretizacao ficam da mesma ordem e cancelam-se na diferenca.

    phi e v entram como parametros do Dymos, opt=False, em vez de controlos.
    Os unicos graus de liberdade que restam sao os valores de estado x, y, psi,
    E em cada no de colocacao, e resolve-los ate os defeitos de colocacao
    ficarem nulos e uma resolucao de viabilidade e nao uma otimizacao. Por isso
    usa sempre o SLSQP do SciPy, disponivel sem dependencias extra, seja qual
    for o driver que o chamador escolhe depois para o problema otimizado.

    Devolve net_energy_j, a energia liquida desta volta nesta malha, e
    state_guess, os perfis de tempo, x, y, psi, phi, v e E ao longo da volta.
    set_initial_guess usa-os como warm start da orbita otimizada: a referencia
    resolvida aqui e um ponto admissivel do problema completo, porque satisfaz
    os mesmos defeitos de colocacao e restricoes de trajeto, CL e zona, so com
    phi e v fixos em vez de livres. A restricao de fronteira explicita
    psi(final) = 2 pi fica de fora, ver include_psi_closure_constraint em
    _build_phase3_trajectory: com phi e v fixos e redundante com os defeitos de
    psi, e mante-la tornaria este sistema de viabilidade sobre-determinado.
    """
    phi_ref = reference["phi_rad"]
    v_ref = reference["v"]

    prob, phase, traj = _build_phase3_trajectory(
        ac, sc, day_of_year, t_solar_hours, duration_s, num_segments, transcription_order,
        include_psi_closure_constraint=False,
    )

    phase.add_parameter("phi", opt=False, val=phi_ref, units="rad", targets=["phi"])
    phase.add_parameter("v", opt=False, val=v_ref, units="m/s", targets=["v"])

    # Objetivo trivial. Com phi e v fixos isto e uma resolucao de viabilidade,
    # por isso o valor do objetivo pouco importa; o que conta e os defeitos de
    # colocacao e as restricoes de fronteira e de trajeto ficarem satisfeitos.
    # Mantem-se o mesmo objetivo do problema otimizado, maximizar E final, por
    # consistencia e sem custo, ver a nota de cabecalho da funcao.
    energy_scale = max(abs(reference["net_energy_j"]), 1000.0)
    phase.add_objective("E", loc="final", ref=-energy_scale)

    driver = om.ScipyOptimizeDriver(optimizer="SLSQP")
    driver.options["maxiter"] = 200
    driver.options["tol"] = 1e-10
    prob.driver = driver

    prob.setup()

    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    prob.set_val(f"{phase_path}.t_initial", 0.0, units="s")
    prob.set_val(f"{phase_path}.t_duration", duration_s, units="s")

    battery_capacity_j = ac["battery_capacity_energy"]
    e_initial = 0.5 * battery_capacity_j
    xs_fraction, x_guess, y_guess, psi_guess, E_guess = _constant_bank_state_profile(
        ac, sc, day_of_year, t_solar_hours, phi_ref, v_ref, duration_s, e_initial
    )

    prob.set_val(f"{phase_path}.states:x", phase.interp("x", xs=xs_fraction, ys=x_guess))
    prob.set_val(f"{phase_path}.states:y", phase.interp("y", xs=xs_fraction, ys=y_guess))
    prob.set_val(f"{phase_path}.states:psi", phase.interp("psi", xs=xs_fraction, ys=psi_guess))
    prob.set_val(f"{phase_path}.states:E", phase.interp("E", xs=xs_fraction, ys=E_guess))
    prob.set_val(f"{phase_path}.parameters:h", sc["altitude_h_loiter"])
    prob.set_val(f"{phase_path}.parameters:t", t_solar_hours)
    prob.set_val(f"{phase_path}.parameters:phi", phi_ref)
    prob.set_val(f"{phase_path}.parameters:v", v_ref)

    result = prob.run_driver()
    if not result.success:
        raise RuntimeError(
            "A volta de referencia nao converge na mesma malha da orbita otimizada, "
            f"num_segments={num_segments}, transcription_order={transcription_order}, motivo: "
            f"{result.exit_status}. Sem uma referencia viavel discretizada nesta malha, a "
            "comparacao do ganho do pranchamento nao e fiavel, ver a nota de cabecalho de "
            "solve_reference_on_mesh."
        )

    time = prob.get_val(f"{phase_path}.timeseries.time", units="s").flatten()
    x = prob.get_val(f"{phase_path}.timeseries.x", units="m").flatten()
    y = prob.get_val(f"{phase_path}.timeseries.y", units="m").flatten()
    psi = prob.get_val(f"{phase_path}.timeseries.psi", units="rad").flatten()
    E = prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()

    return {
        "net_energy_j": float(E[-1] - E[0]),
        "state_guess": {
            "time_fraction": time / duration_s,
            "x": x,
            "y": y,
            "psi": psi,
            "E": E,
            "phi": np.full_like(time, phi_ref),
            "v": np.full_like(time, v_ref),
        },
    }


def build_phase3_problem(
    aircraft_params: dict,
    scenario_params: dict,
    aircraft_name: str = "",
    t_solar_hours: float | None = None,
    num_segments: int = 20,
    transcription_order: int = 3,
) -> tuple[om.Problem, dm.Phase, dict]:
    """Monta o problema de otimizacao da orbita de pranchamento otimo da Fase tres.

    t_solar_hours e obrigatorio: a hora solar local fixa, representativa do
    instante do dia escolhido, ver a nota de cabecalho do modulo. Devolve o
    problema, a fase e o resultado da volta de referencia, necessario para
    reportar o ganho depois de o driver correr. reference inclui net_energy_j,
    ja recalculada na mesma malha da orbita otimizada por
    solve_reference_on_mesh, net_energy_j_analytic, o valor da integracao
    trapezoidal fina usado so para escolher phi_ref e v_ref, e
    mesh_state_guess, a volta de referencia discretizada nesta malha, que
    set_initial_guess usa como warm start.
    """
    if t_solar_hours is None:
        raise ValueError("t_solar_hours e obrigatorio, a Fase tres precisa de uma posicao do sol fixa")

    ac = _aircraft_constants(aircraft_params, aircraft_name=aircraft_name)
    sc = _scenario_constants(scenario_params)
    day_of_year = solar.day_of_year_from_date(sc["date"])
    duration_s = _fixed_duration_s(sc)

    reference = reference_loiter_result(ac, sc, day_of_year, t_solar_hours, duration_s)
    phi_max = _bank_angle_max(ac)
    if reference["phi_rad"] >= phi_max:
        raise ValueError(
            "load_factor_max_n demasiado baixo para o raio e a velocidade de loiter deste cenario, "
            "o pranchamento minimo necessario ja excede o pranchamento maximo estrutural"
        )

    # A energia liquida usada na comparacao do ganho vem da MESMA malha,
    # quadratura e ODE da orbita otimizada, e nao da integracao trapezoidal
    # fina acima, que serve so para escolher phi_ref e v_ref, ver a nota de
    # cabecalho de solve_reference_on_mesh.
    mesh_reference = solve_reference_on_mesh(
        ac, sc, day_of_year, t_solar_hours, duration_s, reference,
        num_segments=num_segments, transcription_order=transcription_order,
    )
    reference["net_energy_j_analytic"] = reference["net_energy_j"]
    reference["net_energy_j"] = mesh_reference["net_energy_j"]
    reference["mesh_state_guess"] = mesh_reference["state_guess"]
    reference["mesh_num_segments"] = num_segments
    reference["mesh_transcription_order"] = transcription_order
    reference["duration_s"] = duration_s

    prob, phase, traj = _build_phase3_trajectory(
        ac, sc, day_of_year, t_solar_hours, duration_s, num_segments, transcription_order
    )

    # Controlos: angulo de pranchamento e velocidade, livres ao longo da
    # volta. Continuidade de valor entre segmentos ja garantida pela
    # transcricao comprimida; continuidade de derivada desligada, pela mesma
    # razao da Fase dois, ver a nota de cabecalho de
    # src/phases/phase2_loiter_solar.py.
    phase.add_control(
        "phi",
        units="rad",
        lower=0.0,
        upper=phi_max,
        ref=max(reference["phi_rad"], np.radians(1.0)),
        continuity=True,
        rate_continuity=False,
    )
    phase.add_control(
        "v",
        units="m/s",
        lower=ac["v_min"],
        upper=ac["v_max"],
        ref=reference["v"],
        continuity=True,
        rate_continuity=False,
    )

    # Objetivo: maximizar o valor final do estado unico de energia. Com o
    # inicial fixo, equivale a maximizar a energia liquida recolhida na volta,
    # energia solar menos energia de propulsao. A escala de referencia usa a
    # magnitude da energia liquida da volta de referencia, ja na mesma malha,
    # que tem a ordem de grandeza certa para esta volta unica, ao contrario da
    # capacidade total da bateria.
    energy_scale = max(abs(reference["net_energy_j"]), 1000.0)
    phase.add_objective("E", loc="final", ref=-energy_scale)

    return prob, phase, reference


def set_initial_guess(
    prob: om.Problem,
    phase: dm.Phase,
    scenario_params: dict,
    t_solar_hours: float,
    reference: dict,
) -> None:
    """Estimativa inicial da orbita otimizada: a propria volta de referencia, discretizada na mesma malha.

    reference vem de build_phase3_problem, ja com mesh_state_guess, os perfis
    de x, y, psi, E, phi e v da volta de referencia resolvida na mesma malha
    por solve_reference_on_mesh. phi e v arrancam constantes a phi_ref e v_ref,
    e x, y, psi, E arrancam dos valores dessa resolucao. "Arrancar da
    referencia" e literal: o ponto de partida do driver e um ponto admissivel
    do problema de otimizacao completo, nao uma aproximacao.

    Nao se semeia um perfil de pranchamento assimetrico deliberado, alto no
    quarto de volta virado ao sol e baixo no resto, para escapar da solucao
    simetrica trivial da referencia. Essa perturbacao pode levar o IPOPT a um
    otimo local genuino mas pior do que a propria referencia, uma violacao da
    garantia de sanidade detetada por assert_optimized_not_worse_than_reference.
    Arrancar da referencia, um ponto ja viavel com energia liquida igual a dela
    por construcao, deixa ao otimizador local so a opcao de melhorar ou ficar
    igual. Se ficar preso perto dela, o ganho reportado fica perto de zero, que
    e um resultado honesto e nao uma violacao da garantia de sanidade.
    """
    sc = _scenario_constants(scenario_params)
    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    state_guess = reference["mesh_state_guess"]

    prob.set_val(f"{phase_path}.t_initial", 0.0, units="s")
    prob.set_val(f"{phase_path}.t_duration", reference["duration_s"], units="s")

    xs_fraction = state_guess["time_fraction"]
    prob.set_val(f"{phase_path}.states:x", phase.interp("x", xs=xs_fraction, ys=state_guess["x"]))
    prob.set_val(f"{phase_path}.states:y", phase.interp("y", xs=xs_fraction, ys=state_guess["y"]))
    prob.set_val(f"{phase_path}.states:psi", phase.interp("psi", xs=xs_fraction, ys=state_guess["psi"]))
    prob.set_val(f"{phase_path}.states:E", phase.interp("E", xs=xs_fraction, ys=state_guess["E"]))

    prob.set_val(f"{phase_path}.controls:phi", phase.interp("phi", xs=xs_fraction, ys=state_guess["phi"]))
    prob.set_val(f"{phase_path}.controls:v", phase.interp("v", xs=xs_fraction, ys=state_guess["v"]))

    prob.set_val(f"{phase_path}.parameters:h", sc["altitude_h_loiter"])
    prob.set_val(f"{phase_path}.parameters:t", t_solar_hours)


def extract_solution_state(prob: om.Problem, duration_s: float) -> dict:
    """Extrai o perfil de tempo, estados e controlos de um problema ja resolvido.

    Serve o refinamento sucessivo de malha: se a malha mais fina nao convergir
    a partir da estimativa inicial habitual, ver set_initial_guess, tenta-se de
    novo a partir da solucao convergida de uma malha mais grosseira,
    interpolada para a malha nova, ver set_initial_guess_from_solution.
    """
    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    time = prob.get_val(f"{phase_path}.timeseries.time", units="s").flatten()
    return {
        "time_fraction": time / duration_s,
        "x": prob.get_val(f"{phase_path}.timeseries.x", units="m").flatten(),
        "y": prob.get_val(f"{phase_path}.timeseries.y", units="m").flatten(),
        "psi": prob.get_val(f"{phase_path}.timeseries.psi", units="rad").flatten(),
        "E": prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten(),
        "phi": prob.get_val(f"{phase_path}.timeseries.phi", units="rad").flatten(),
        "v": prob.get_val(f"{phase_path}.timeseries.v", units="m/s").flatten(),
    }


def set_initial_guess_from_solution(
    prob: om.Problem,
    phase: dm.Phase,
    scenario_params: dict,
    t_solar_hours: float,
    duration_s: float,
    solution_state: dict,
) -> None:
    """Estimativa inicial da orbita otimizada a partir de uma solucao ja convergida noutra malha.

    Refinamento sucessivo: quando a malha mais fina nao converge a partir da
    estimativa habitual de set_initial_guess, usa-se a solucao convergida da
    malha anterior, mais grosseira, interpolada para os nos da malha nova por
    phase.interp. Fica muito mais perto do otimo do que a heuristica generica.
    Ver extract_solution_state.
    """
    sc = _scenario_constants(scenario_params)
    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"

    prob.set_val(f"{phase_path}.t_initial", 0.0, units="s")
    prob.set_val(f"{phase_path}.t_duration", duration_s, units="s")

    xs_fraction = solution_state["time_fraction"]
    prob.set_val(f"{phase_path}.states:x", phase.interp("x", xs=xs_fraction, ys=solution_state["x"]))
    prob.set_val(f"{phase_path}.states:y", phase.interp("y", xs=xs_fraction, ys=solution_state["y"]))
    prob.set_val(f"{phase_path}.states:psi", phase.interp("psi", xs=xs_fraction, ys=solution_state["psi"]))
    prob.set_val(f"{phase_path}.states:E", phase.interp("E", xs=xs_fraction, ys=solution_state["E"]))
    prob.set_val(f"{phase_path}.controls:phi", phase.interp("phi", xs=xs_fraction, ys=solution_state["phi"]))
    prob.set_val(f"{phase_path}.controls:v", phase.interp("v", xs=xs_fraction, ys=solution_state["v"]))

    prob.set_val(f"{phase_path}.parameters:h", sc["altitude_h_loiter"])
    prob.set_val(f"{phase_path}.parameters:t", t_solar_hours)


def optimized_net_energy_j(prob: om.Problem) -> float:
    """Energia liquida recolhida na volta otimizada, valor final menos inicial do estado E."""
    phase_path = f"{TRAJECTORY_NAME}.{PHASE_NAME}"
    E = prob.get_val(f"{phase_path}.timeseries.E", units="J").flatten()
    return float(E[-1] - E[0])


def assert_optimized_not_worse_than_reference(
    prob: om.Problem, reference: dict, relative_tolerance: float = 1e-3
) -> None:
    """Verificacao de sanidade: a energia otimizada nunca pode ficar abaixo da referencia.

    A volta de referencia, resolvida na mesma malha por solve_reference_on_mesh,
    e um ponto admissivel do problema de otimizacao completo: satisfaz as mesmas
    restricoes de fronteira e de trajeto, com phi e v fixos ao valor constante
    em vez de livres. Por isso a orbita otimizada, que parte de um perfil
    ancorado a essa referencia, ver set_initial_guess, nunca deveria fechar com
    energia liquida menor do que ela. A tolerancia e relativa a magnitude da
    energia de referencia, para acomodar o ruido numerico normal do driver
    perto do otimo, tipicamente muito menor do que o ganho fisico procurado.

    Se a verificacao falhar levanta um erro claro: a comparacao ou o otimizador
    estao inconsistentes, por exemplo porque a referencia deixou de ser
    admissivel para este problema ou o driver nao convergiu de facto apesar da
    flag de sucesso. O numero do ganho nao vale nada nesse caso e nao deve ser
    reportado.
    """
    optimized = optimized_net_energy_j(prob)
    reference_energy = reference["net_energy_j"]
    tolerance_j = max(abs(reference_energy), 1.0) * relative_tolerance
    if optimized < reference_energy - tolerance_j:
        raise RuntimeError(
            f"Energia liquida otimizada ({optimized:.3f} J) menor do que a da volta de referencia "
            f"({reference_energy:.3f} J) para alem da tolerancia ({tolerance_j:.3f} J, "
            f"{relative_tolerance * 100:.2f}% da referencia). A volta de referencia deveria ser um "
            "ponto admissivel do problema de otimizacao, ver solve_reference_on_mesh; isto indica "
            "uma inconsistencia entre a comparacao e o otimizador, e o ganho do pranchamento "
            "reportado nao e valido, ver a nota de cabecalho de assert_optimized_not_worse_than_reference."
        )


def bank_gain_j(prob: om.Problem, reference: dict) -> float:
    """Ganho de energia liquida por volta do pranchamento otimo face ao loiter de referencia.

    Diferenca entre a energia liquida recolhida na orbita de pranchamento otimo
    e a mesma grandeza na volta de referencia, pranchamento minimo constante.
    Ambas fecham na mesma duracao fixa e sao calculadas na mesma malha de
    colocacao, ver a nota de cabecalho do modulo e solve_reference_on_mesh.
    Antes de devolver, assert_optimized_not_worse_than_reference verifica que a
    energia otimizada nao ficou abaixo da referencia (garantia de sanidade). Um
    ganho negativo para alem do ruido numerico significa que a comparacao nao
    e fiavel, e nao que o pranchamento assimetrico piora a energia.
    """
    assert_optimized_not_worse_than_reference(prob, reference)
    return optimized_net_energy_j(prob) - reference["net_energy_j"]

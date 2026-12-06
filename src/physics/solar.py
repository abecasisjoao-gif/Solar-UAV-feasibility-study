"""Componente do modelo solar fotovoltaico.

Implementa o modelo de irradiancia de ceu limpo r.sun, reimplementado
pela Parada no capitulo 5 da tese, 2016. Ceu limpo na base, feixe direto
mais componente difusa, sem nuvens dinamicas nem sombreamento
instantaneo. Um indice de ceu limpo climatologico opcional, kc, entra
como derating medio constante sobre o resultado de ceu limpo, para
aproximar o ceu real. Por omissao kc vale 1, ceu limpo.

As funcoes de geometria e irradiancia solar estao escritas como funcoes
puras ao nivel do modulo, independentes do OpenMDAO, para poderem ser
testadas diretamente sem montar um problema. O componente SolarPowerComp
e uma camada fina por cima destas funcoes, que expoe as entradas e
saidas necessarias ao ODE de loiter.

Fase tres, pranchamento do painel para o sol. O fator sin(h0) da equacao
do feixe direto e o cosseno do angulo de incidencia do feixe numa
superficie horizontal, ou seja, o produto escalar entre o vetor unitario
do sol e a normal do painel quando essa normal e vertical. Por isso o
feixe direto e escrito aqui como um produto escalar entre o vetor do sol
e a entrada panel_normal, com panel_normal por omissao vertical,
(0, 0, 1), o painel horizontal das Fases zero e dois. O vetor do sol,
devolvido por sun_vector_earth_frame, tem agora as tres componentes
preenchidas, leste, norte e cima, a partir da elevacao e do azimute
solar, ver solar_azimuth. panel_normal_vector e PanelNormalComp inclinam
essa normal com o angulo de pranchamento phi e o rumo psi da aeronave,
usados pelo Loiter3DODE da Fase tres em src/ode/loiter_ode_3d.py. A
componente difusa usa o fator de vista de ceu isotropico de
clear_sky_diffuse_tilted, que se reduz a difusa horizontal exata quando
o painel esta na horizontal, panel_normal igual a (0, 0, 1).
"""
from __future__ import annotations

import datetime

import numpy as np
import openmdao.api as om

from src.io import params

SOLAR_CONSTANT_I0 = 1367.0  # W/m**2, irradiancia extraterrestre normal media


def effective_harvest_efficiency(aircraft_params: dict, aircraft_name: str = "") -> float:
    """Eficiencia efetiva da cadeia de recolha solar, produto de seis fatores separados.

    Substitui o escalar unico anterior, harvest_chain_efficiency_min e
    max, que reproduzia o pico do array publicado por coincidencia
    numerica: esse pico, 280 W sobre 1.4 m2, ja e a eficiencia por area
    do array, celula e empacotamento incluidos, e multiplicar essa
    eficiencia por camber e MPPT sobre esse valor duplicava o
    empacotamento, colhendo cerca de vinte a vinte e cinco por cento de
    sol a mais do que a fisica permite. Os seis fatores do YAML de
    aeronave, campo solar, sao: areal_efficiency, a eficiencia por area
    do array, que ja inclui celula e packing; camber, a perda por as
    celulas seguirem um perfil com curvatura; mppt_tracking, a
    eficiencia de seguimento do ponto de potencia maxima;
    temperature_derate, a perda por temperatura das celulas; e
    conversion, a perda do conversor buck entre o MPPT e a bateria; e
    mismatch_wiring, as perdas por desajuste entre celulas e cablagem. O
    produto destes seis fatores e o efetivo irradiancia para bateria,
    devolvido aqui e consumido por SolarPowerComp atraves da entrada
    harvest_efficiency, que continua um escalar unico, sem mudar.
    """

    def rv(path):
        value, _ = params.require_value(aircraft_params, path, aircraft_name=aircraft_name)
        return value

    areal_efficiency = rv("solar.areal_efficiency")
    camber = rv("solar.camber")
    mppt_tracking = rv("solar.mppt_tracking")
    temperature_derate = rv("solar.temperature_derate")
    conversion = rv("solar.conversion")
    mismatch_wiring = rv("solar.mismatch_wiring")

    return areal_efficiency * camber * mppt_tracking * temperature_derate * conversion * mismatch_wiring


def day_of_year_from_date(date_value: str) -> int:
    """Converte uma data ISO, aaaa-mm-dd, no dia do ano, 1 a 365 ou 366."""
    return datetime.date.fromisoformat(str(date_value)).timetuple().tm_yday


def _day_angle(day_of_year) -> np.ndarray:
    """Angulo do dia j_linha, em radianos, j_linha = 2 pi j / 365.25."""
    return 2.0 * np.pi * day_of_year / 365.25


def solar_declination(day_of_year) -> np.ndarray:
    """Declinacao solar delta, em radianos, formula de Bourges reimplementada pela Parada.

    delta = arcsin(0.3978 sin(j_linha - 1.4 + 0.0355 sin(j_linha - 0.0489)))
    """
    j_linha = _day_angle(day_of_year)
    return np.arcsin(0.3978 * np.sin(j_linha - 1.4 + 0.0355 * np.sin(j_linha - 0.0489)))


def earth_sun_distance_correction(day_of_year) -> np.ndarray:
    """Fator de correcao e da distancia Terra-Sol, e = 1 + 0.03344 cos(j_linha - 0.048869)."""
    j_linha = _day_angle(day_of_year)
    return 1.0 + 0.03344 * np.cos(j_linha - 0.048869)


def extraterrestrial_irradiance_normal(day_of_year) -> np.ndarray:
    """Irradiancia extraterrestre normal G0 = I0 e, em W/m**2."""
    return SOLAR_CONSTANT_I0 * earth_sun_distance_correction(day_of_year)


def hour_angle(t_hours):
    """Angulo horario TH, em radianos, TH = 0.261799 (t - 12), t em horas decimais."""
    return 0.261799 * (t_hours - 12.0)


def solar_elevation_sin(t_hours, latitude_rad, declination_rad):
    """Seno da altitude solar h0.

    sin(h0) = cos(psi) cos(delta) cos(TH) + sin(psi) sin(delta)
    """
    th = hour_angle(t_hours)
    return np.cos(latitude_rad) * np.cos(declination_rad) * np.cos(th) + np.sin(latitude_rad) * np.sin(
        declination_rad
    )


def sun_vector_earth_frame(t_hours, latitude_rad, declination_rad):
    """Vetor unitario do sol num referencial de terra, leste, norte, cima.

    vetor do sol = (cos(h0) cos(A0), cos(h0) sin(A0), sin(h0))

    com h0 a elevacao solar e A0 o azimute solar medido a partir do
    Norte, sentido horario, Este a 90 graus, a convencao de bussola. Em
    vez de passar por A0 explicitamente, as componentes leste e norte
    sao obtidas por uma identidade trigonometrica direta que cancela o
    cos(h0) do denominador:

        leste = cos(h0) sin(A0) = -cos(delta) sin(TH)
        norte = cos(h0) cos(A0) = (sin(delta) - sin(h0) sin(psi)) / cos(psi)

    Esta forma evita dividir por cos(h0), que se anularia com o sol no
    zenite, e evita tambem arctan2, que nao aceita entrada complexa, por
    isso mantem-se segura sob perturbacao complexa do complex step. A
    derivacao e a verificacao numerica, norma unitaria e sinal fisico do
    azimute em varios casos de referencia, estao documentadas no teste
    correspondente em tests/test_solar.py. Devolve um array com a ultima
    dimensao de tamanho tres, leste, norte, cima, do mesmo tipo, real ou
    complexo, que as entradas.
    """
    th = hour_angle(t_hours)
    sin_h0 = solar_elevation_sin(t_hours, latitude_rad, declination_rad)

    east = -np.cos(declination_rad) * np.sin(th)
    north = (np.sin(declination_rad) - sin_h0 * np.sin(latitude_rad)) / np.cos(latitude_rad)
    up = sin_h0

    east, north, up = np.broadcast_arrays(east, north, up)
    return np.stack([east, north, up], axis=-1)


def solar_azimuth(t_hours, latitude_rad, declination_rad):
    """Azimute solar A0, em radianos, medido a partir do Norte, sentido horario, Este a 90 graus.

    Funcao de conveniencia para testes e para relatorios, obtida por
    arctan2 das componentes leste e norte de sun_vector_earth_frame.
    arctan2 nao aceita entrada complexa, por isso esta funcao nao e usada
    dentro de nenhum caminho diferenciado por complex step, so para
    verificacao e para reportar o angulo em graus nos resultados da Fase
    tres. A propria potencia de feixe inclinada, em SolarPowerComp, usa
    sun_vector_earth_frame diretamente, sem passar por este angulo.
    """
    sun_vector = sun_vector_earth_frame(t_hours, latitude_rad, declination_rad)
    east = np.real(sun_vector[..., 0])
    north = np.real(sun_vector[..., 1])
    return np.arctan2(east, north) % (2.0 * np.pi)


def time_for_target_elevation(day_of_year, latitude_rad, target_elevation_rad, morning: bool = True) -> float:
    """Hora solar local, horas decimais, em que a elevacao solar atinge um dado valor alvo.

    Generalizacao de sunrise_time_hours para uma elevacao alvo qualquer
    em vez de zero, usada pela Fase tres para escolher um instante do dia
    representativo de sol baixo ou de sol alto, ver a nota de cabecalho
    de src/phases/phase3_loiter_3d.py. Mesma inversao exata da equacao de
    elevacao solar, cos(TH) = (sin(alvo) - sin(psi) sin(delta)) /
    (cos(psi) cos(delta)), resolvida para o angulo horario TH, com
    morning a escolher o ramo antes do meio-dia, TH negativo, ou depois,
    TH positivo. O argumento do arco cosseno e limitado a [-1, 1], tal
    como em sunrise_time_hours, para latitudes, epocas ou elevacoes alvo
    em que a elevacao pedida nunca e atingida nesse dia.
    """
    declination_rad = solar_declination(day_of_year)
    cos_th = (np.sin(target_elevation_rad) - np.sin(latitude_rad) * np.sin(declination_rad)) / (
        np.cos(latitude_rad) * np.cos(declination_rad)
    )
    cos_th = float(np.clip(cos_th, -1.0, 1.0))
    th = -np.arccos(cos_th) if morning else np.arccos(cos_th)
    return 12.0 + th / 0.261799


def sunrise_time_hours(day_of_year, latitude_rad) -> float:
    """Hora solar local do nascer do sol, horas decimais, obtida da mesma equacao da altitude solar.

    Inverte sin(h0) = 0 em ordem a TH: cos(TH) = -tan(psi) tan(delta), com
    o ramo negativo, antes do meio-dia, a corresponder ao nascer do sol.
    Nao introduz nenhuma constante nova, e a mesma formula de altitude
    solar usada em solar_elevation_sin, so resolvida para sin(h0) igual a
    zero. Usado pela Fase zero para comecar a integracao diaria no
    instante em que a recarga solar passa a estar disponivel, em vez de a
    meia-noite, consistente com a operacao tipica de descolagem ao
    amanhecer de um UAV solar persistente. Em latitudes ou epocas de dia
    ou noite polar, o argumento do arco cosseno e limitado a [-1, 1].
    """
    declination_rad = solar_declination(day_of_year)
    cos_th_sunrise = -np.tan(latitude_rad) * np.tan(declination_rad)
    cos_th_sunrise = float(np.clip(cos_th_sunrise, -1.0, 1.0))
    th_sunrise = -np.arccos(cos_th_sunrise)
    return 12.0 + th_sunrise / 0.261799


def _clip_unit_real(x):
    """Clipa a parte real de x ao intervalo [-1, 1], preservando a parte imaginaria.

    Usado antes de arcsin para absorver erros de arredondamento de ponto
    flutuante que poderiam levar sin(h0) ligeiramente para fora do
    dominio, sem quebrar a derivada por complex step, que depende da
    parte imaginaria se manter intacta.
    """
    if np.iscomplexobj(x):
        return np.clip(x.real, -1.0, 1.0) + 1j * x.imag
    return np.clip(x, -1.0, 1.0)


def _relative_optical_air_mass(sin_h0, altitude_m):
    """Massa de ar otica relativa mopt, corrigida de refracao e de altitude.

    A correcao de refracao e a formula classica de Kasten e Young,
    reimplementada por Rigollier et al. no modelo ESRA que a Parada
    segue, e usa a altitude solar em graus. De noite, sin(h0) <= 0,
    substitui-se por um angulo residual pequeno e positivo so para
    manter a cadeia de calculo bem definida, sem NaN nem quebra da
    derivada por complex step, o resultado final e sempre anulado a
    jusante, em SolarPowerComp, com base no sin(h0) verdadeiro.
    """
    sin_h0_safe = np.where(np.real(sin_h0) > 0.0, sin_h0, 1e-3)
    h0 = np.arcsin(_clip_unit_real(sin_h0_safe))
    # np.degrees e np.radians nao aceitam entrada complexa, a conversao
    # e feita aqui a mao para se manter segura sob complex step.
    h0_deg = h0 * (180.0 / np.pi)

    delta_h0_ref_deg = (
        0.061359
        * (0.1594 + 1.123 * h0_deg + 0.065656 * h0_deg**2)
        / (1.0 + 28.9344 * h0_deg + 277.3971 * h0_deg**2)
    )
    h0_ref_deg = h0_deg + delta_h0_ref_deg

    p_over_p0 = np.exp(-altitude_m / 8434.5)
    h0_ref_rad = h0_ref_deg * (np.pi / 180.0)
    denom = np.sin(h0_ref_rad) + 0.50572 * (h0_ref_deg + 6.07995) ** (-1.6364)
    return p_over_p0 / denom


def _rayleigh_optical_thickness(mopt):
    """Espessura otica de Rayleigh dR, formula em dois ramos consoante mopt."""
    mopt_re = np.real(mopt)
    dR_low = 1.0 / (6.6296 + 1.7513 * mopt - 0.1202 * mopt**2 + 0.0065 * mopt**3 - 0.00013 * mopt**4)
    dR_high = 1.0 / (10.4 + 0.718 * mopt)
    return np.where(mopt_re <= 20.0, dR_low, dR_high)


def clear_sky_beam_normal(day_of_year, sin_h0, altitude_m, linke_turbidity):
    """Feixe direto normal de ceu limpo B0c, em W/m**2.

    B0c = G0 exp(-0.8662 TLK mopt dR)
    """
    G0 = extraterrestrial_irradiance_normal(day_of_year)
    mopt = _relative_optical_air_mass(sin_h0, altitude_m)
    dR = _rayleigh_optical_thickness(mopt)
    return G0 * np.exp(-0.8662 * linke_turbidity * mopt * dR)


def clear_sky_diffuse_horizontal(day_of_year, sin_h0, linke_turbidity):
    """Componente difusa de ceu limpo na horizontal, Dhc, em W/m**2."""
    G0 = extraterrestrial_irradiance_normal(day_of_year)
    tlk = linke_turbidity

    Tn = -0.015843 + 0.030543 * tlk + 0.0003797 * tlk**2
    a1_linha = 0.26463 - 0.061581 * tlk + 0.0031408 * tlk**2
    a1 = a1_linha if (a1_linha * Tn) >= 0.0022 else 0.0022 / Tn
    a2 = 2.04020 + 0.018945 * tlk - 0.011161 * tlk**2
    a3 = -1.3025 + 0.039231 * tlk + 0.0085079 * tlk**2

    Fd = a1 + a2 * sin_h0 + a3 * sin_h0**2
    return G0 * Tn * Fd


def clear_sky_diffuse_tilted(diffuse_horizontal, cos_tilt):
    """Componente difusa de ceu limpo num painel inclinado, aproximacao de vista de ceu isotropico.

    Dtc = Dhc (1 + cos(tilt)) / 2

    com tilt o angulo entre a normal do painel e a vertical, cos(tilt)
    igual a um para o painel horizontal, componente z da normal. E uma
    aproximacao isotropica, a radiacao difusa distribui-se por igual em
    todas as direcoes do hemisferio celeste visivel, sem favorecer a
    zona junto ao sol, razoavel para um modelo de ceu limpo de primeira
    ordem, ver a nota de cabecalho do modulo. Reduz-se exatamente a
    diffuse_horizontal quando cos_tilt e um, o painel horizontal das
    Fases zero e dois.
    """
    return diffuse_horizontal * (1.0 + cos_tilt) / 2.0


def panel_normal_vector(bank_angle_phi, heading_psi):
    """Normal do painel solar, montado na asa, em funcao do pranchamento phi e do rumo psi.

    Voo nivelado, angulo de trajetoria gamma aproximadamente zero, ver a
    nota de cabecalho de src/phases/phase3_loiter_3d.py. Com a aeronave
    pranchada de phi, a normal inclina-se para o interior da volta, a
    componente horizontal da sustentacao tem de apontar para o centro da
    volta coordenada, a mesma relacao psi_dot = g tan(phi) / v de
    Kinematics3DComp em src/ode/loiter_ode_3d.py:

        vetor de rumo horizontal = (cos(psi), sin(psi), 0)
        vetor lateral, interior da volta = (-sin(psi), cos(psi), 0)
        normal do painel = cos(phi) (0, 0, 1) + sin(phi) vetor lateral

    ou seja, normal = (-sin(phi) sin(psi), sin(phi) cos(psi), cos(phi)).
    Verificado por integracao direta da cinematica: com phi e psi_dot
    ligados por psi_dot = g tan(phi) / v > 0 para phi > 0, a trajetoria
    x = R sin(psi), y = R (1 - cos(psi)) descreve um circulo centrado em
    (0, R), ou seja o centro da volta fica na direcao (-sin(psi), cos(psi))
    a partir da posicao instantanea, exatamente o vetor lateral usado
    aqui, tal como exige o equilibrio de forcas de uma volta coordenada,
    a componente horizontal da sustentacao aponta para o centro da volta.
    Para phi igual a zero reduz-se a (0, 0, 1), o painel horizontal das
    Fases zero e dois. A componente vertical, cos(phi), e tambem
    cos(tilt) usado por clear_sky_diffuse_tilted. Devolve um array com a
    ultima dimensao de tamanho tres, seguro sob perturbacao complexa do
    complex step, so sin e cos, sem nenhum ramo condicional.
    """
    normal_x = -np.sin(bank_angle_phi) * np.sin(heading_psi)
    normal_y = np.sin(bank_angle_phi) * np.cos(heading_psi)
    normal_z = np.cos(bank_angle_phi) * np.ones_like(heading_psi)
    normal_x, normal_y, normal_z = np.broadcast_arrays(normal_x, normal_y, normal_z)
    return np.stack([normal_x, normal_y, normal_z], axis=-1)


def clear_sky_global_horizontal(day_of_year, t_hours, latitude_rad, altitude_m, linke_turbidity):
    """Irradiancia global de ceu limpo numa superficie horizontal, Ghc, em W/m**2.

    Funcao de conveniencia para testes e para a Fase zero, equivalente a
    SolarPowerComp com panel_normal vertical e kc igual a 1. Ghc = Bhc +
    Dhc, com Bhc = B0c sin(h0), e nula quando o sol esta abaixo do
    horizonte.
    """
    declination = solar_declination(day_of_year)
    sin_h0 = solar_elevation_sin(t_hours, latitude_rad, declination)

    B0c = clear_sky_beam_normal(day_of_year, sin_h0, altitude_m, linke_turbidity)
    Bhc = B0c * sin_h0
    Dhc = clear_sky_diffuse_horizontal(day_of_year, sin_h0, linke_turbidity)

    Ghc = Bhc + Dhc
    return np.where(np.real(sin_h0) <= 0.0, 0.0, Ghc)


def daily_irradiation_horizontal(
    day_of_year, latitude_rad, altitude_m, linke_turbidity, n_points: int = 289
) -> float:
    """Irradiacao diaria de ceu limpo numa superficie horizontal, integral de Ghc ao longo do dia, em J/m**2.

    Funcao de conveniencia para a validacao da Fase zero, usada para
    comparar contra um valor de irradiacao diaria de referencia, ver a
    nota de validacao no topo de src/phases/phase0_reproduce.py. Integra
    clear_sky_global_horizontal ao longo de vinte e quatro horas pela
    regra do trapezio, por omissao a cada cinco minutos, precisao mais do
    que suficiente para uma curva de irradiancia suave ao longo do dia.
    """
    t_hours = np.linspace(0.0, 24.0, n_points)
    Ghc = clear_sky_global_horizontal(day_of_year, t_hours, latitude_rad, altitude_m, linke_turbidity)
    return float(np.trapezoid(Ghc, t_hours * 3600.0))


class SolarPowerComp(om.ExplicitComponent):
    """Potencia eletrica solar recolhida por um painel, modelo de ceu limpo da Parada, cap. 5.

    Entradas: tempo solar local t, em horas decimais no relogio de 24
    horas, e altura h, em metros, usada na correcao de massa de ar por
    altitude. Parametros de inicializacao: dia do ano, latitude do
    cenario, turbidez de Linke, indice de ceu limpo climatologico, area
    de painel e eficiencia da cadeia de recolha, todos vindos do YAML de
    cenario ou de aeronave. Saida: potencia solar recolhida P_solar, em
    watts, nula quando o sol esta abaixo do horizonte.

    As derivadas sao obtidas por complex step, dada a complexidade da
    formula empirica de ceu limpo, com varios ramos e correlacoes
    encadeadas, que tornaria a derivacao analitica longa e fragil sem
    ganho pratico. O compute() foi escrito para ser seguro sob
    perturbacao complexa, ver as notas nas funcoes auxiliares acima.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("day_of_year", types=(int, float), desc="Dia do ano, 1 a 366")
        self.options.declare("latitude", types=float, desc="Latitude do cenario, em graus")
        self.options.declare("linke_turbidity", types=float, desc="Turbidez de Linke TLK, adimensional")
        self.options.declare(
            "clearness_index",
            types=float,
            default=1.0,
            desc="Indice de ceu limpo climatologico kc, adimensional, 1 para ceu limpo",
        )
        self.options.declare("panel_area", types=float, desc="Area de paineis solares, em m**2")
        self.options.declare(
            "harvest_efficiency", types=float, desc="Eficiencia da cadeia de recolha solar, adimensional"
        )

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("t", shape=(nn,), units="h", desc="Tempo solar local, horas decimais, relogio de 24 horas")
        self.add_input("h", shape=(nn,), units="m", desc="Altura, usada na correcao de massa de ar por altitude")

        default_normal = np.zeros((nn, 3))
        default_normal[:, 2] = 1.0
        self.add_input(
            "panel_normal",
            val=default_normal,
            units=None,
            desc=(
                "Vetor unitario da normal do painel. Por omissao vertical, (0, 0, 1), "
                "painel horizontal das Fases zero e dois. Na Fase tres vem de "
                "PanelNormalComp, inclinado com o pranchamento da aeronave para o sol."
            ),
        )

        self.add_output("solar_elevation", shape=(nn,), units="rad", desc="Altitude solar h0")
        self.add_output(
            "solar_irradiance", shape=(nn,), units="W/m**2", desc="Irradiancia global no plano do painel, apos kc"
        )
        self.add_output("P_solar", shape=(nn,), units="W", desc="Potencia eletrica solar recolhida")

        # solar_elevation depende so de t, altura e normal do painel nao
        # entram na geometria solar, so na projecao do feixe e na massa
        # de ar. Declarado a parte para nao acusar derivadas nulas.
        self.declare_partials("solar_elevation", "t", method="cs")
        self.declare_partials(["solar_irradiance", "P_solar"], ["t", "h", "panel_normal"], method="cs")

    def compute(self, inputs, outputs):
        j = self.options["day_of_year"]
        psi_rad = np.radians(self.options["latitude"])
        tlk = self.options["linke_turbidity"]
        kc = self.options["clearness_index"]
        area = self.options["panel_area"]
        eta_harvest = self.options["harvest_efficiency"]

        t = inputs["t"]
        z = inputs["h"]
        panel_normal = inputs["panel_normal"]

        declination = solar_declination(j)
        sin_h0 = solar_elevation_sin(t, psi_rad, declination)
        h0 = np.arcsin(_clip_unit_real(sin_h0))

        B0c = clear_sky_beam_normal(j, sin_h0, z, tlk)
        Dhc = clear_sky_diffuse_horizontal(j, sin_h0, tlk)

        # Vetor unitario do sol, leste, norte, cima, ver
        # sun_vector_earth_frame. O produto escalar com panel_normal
        # vertical, (0, 0, 1), reduz-se exatamente a sin(h0), reproduzindo
        # a formula da Parada para o painel horizontal das Fases zero e
        # dois, ver o teste correspondente em tests/test_solar.py.
        sun_vector = sun_vector_earth_frame(t, psi_rad, declination)
        cos_incidence = np.sum(sun_vector * panel_normal, axis=-1)
        # Um painel de costas para o sol nao recebe feixe direto.
        cos_incidence = np.where(np.real(cos_incidence) > 0.0, cos_incidence, 0.0)

        Bhc = B0c * cos_incidence
        # Difusa inclinada, fator de vista de ceu isotropico, ver
        # clear_sky_diffuse_tilted. cos(tilt) e a componente vertical de
        # panel_normal, cos(phi) quando a normal vem de
        # panel_normal_vector. Reduz-se a Dhc exata para o painel
        # horizontal, componente vertical igual a um.
        Dtc = clear_sky_diffuse_tilted(Dhc, panel_normal[..., 2])
        Ghc = Bhc + Dtc
        Ghc = np.where(np.real(sin_h0) <= 0.0, 0.0, Ghc)

        G = Ghc * kc

        outputs["solar_elevation"] = h0
        outputs["solar_irradiance"] = G
        outputs["P_solar"] = eta_harvest * area * G


class PanelNormalComp(om.ExplicitComponent):
    """Normal do painel solar a partir do angulo de pranchamento phi e do rumo psi.

    Alimenta a entrada panel_normal de SolarPowerComp na Fase tres, ver
    panel_normal_vector acima para a formula e a nota de cabecalho do
    modulo. Voo nivelado, angulo de trajetoria gamma aproximadamente
    zero, ver a nota de cabecalho de src/phases/phase3_loiter_3d.py.
    Derivadas analiticas, a formula e simples o suficiente para nao
    precisar de complex step.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("phi", shape=(nn,), units="rad", desc="Angulo de pranchamento")
        self.add_input("psi", shape=(nn,), units="rad", desc="Rumo da aeronave")
        self.add_output(
            "panel_normal", shape=(nn, 3), units=None, desc="Vetor unitario da normal do painel, leste, norte, cima"
        )

        # Cada uma das tres componentes de panel_normal, por no, depende
        # de phi e de psi desse mesmo no, nunca de outro no, por isso a
        # esparsidade e blocos de 3 linhas por 1 coluna, repetidos por no.
        node_index = np.repeat(np.arange(nn), 3)
        component_rows = np.arange(3 * nn)
        self.declare_partials("panel_normal", "phi", rows=component_rows, cols=node_index)
        self.declare_partials("panel_normal", "psi", rows=component_rows, cols=node_index)

    def compute(self, inputs, outputs):
        phi = inputs["phi"]
        psi = inputs["psi"]
        outputs["panel_normal"] = panel_normal_vector(phi, psi)

    def compute_partials(self, inputs, partials):
        phi = inputs["phi"]
        psi = inputs["psi"]
        nn = self.options["num_nodes"]

        dnx_dphi = -np.cos(phi) * np.sin(psi)
        dny_dphi = np.cos(phi) * np.cos(psi)
        dnz_dphi = -np.sin(phi)

        dnx_dpsi = -np.sin(phi) * np.cos(psi)
        dny_dpsi = -np.sin(phi) * np.sin(psi)
        dnz_dpsi = np.zeros(nn)

        # Intercalado por no, x, y, z, para bater certo com rows =
        # component_rows = arange(3 nn) declarado em setup().
        partials["panel_normal", "phi"] = np.stack([dnx_dphi, dny_dphi, dnz_dphi], axis=-1).flatten()
        partials["panel_normal", "psi"] = np.stack([dnx_dpsi, dny_dpsi, dnz_dpsi], axis=-1).flatten()

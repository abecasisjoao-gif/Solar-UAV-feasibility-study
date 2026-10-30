"""ODE de loiter, usado pelas Fases zero, dois e tres.

Ao contrario da Fase um (plano vertical), o loiter e um voo nivelado
quase-estacionario de vigilancia, com altura e velocidade aproximadamente
constantes. A bateria carrega ou descarrega consoante o balanco entre a
potencia solar captada e a potencia eletrica de voo requerida. Aqui nao ha
dinamica de posicao ao longo da orbita, porque nas Fases zero e dois o painel
e horizontal e a potencia solar depende so da elevacao solar e da hora do dia,
nao da orientacao da aeronave em torno do ponto de loiter, ver
src/physics/solar.py.

Voo nivelado por construcao, um so grau de liberdade de voo:

O loiter e sempre voo nivelado, com sustentacao igual ao peso. Receber a
velocidade v e o coeficiente de sustentacao CL como duas entradas
independentes, e impor depois essa igualdade como restricao de trajeto, amarra
os dois controlos por uma quase-igualdade em cada no e deixa a matriz de
restricoes quase singular. Por isso o LoiterODE recebe so a velocidade v e
calcula internamente o CL de equilibrio:

    CL = 2 m g / (rho v^2 S)

A sustentacao iguala o peso exatamente, por construcao, e o arrasto usa este
CL calculado. O voo reduz-se a um unico grau de liberdade, a velocidade, como
pede a formulacao fisica do loiter. Ver LevelFlightCLComp abaixo.

Estado principal, energia da bateria E:

    P_net = P_solar - P_out
    P_out = P_propulsion + P_system_load

A bateria tem capacidade finita e o excedente solar ao meio-dia nao pode
acumular-se para alem dela; a tese da Parada modela este limite de forma
explicita, porque as baterias nao conseguem reter toda a energia solar. A
descarga nunca e limitada, mas a carga e travada de forma suave a medida que a
energia se aproxima da capacidade, por um fator de aceitacao de carga a(E)
entre um e zero, para nao partir as derivadas usadas pelo otimizador nas
Fases dois e tres:

    E_dot = P_net,            se P_net <= 0, descarga sempre permitida
    E_dot = P_net * a(E),     se P_net > 0

a(E) vale um para energia abaixo de E_capacidade menos uma largura w e decresce
suavemente ate zero em E_capacidade, por um polinomio cubico do tipo
smoothstep, continuo e de derivada continua nas duas fronteiras da transicao,
por isso seguro para o otimizador de gradiente das Fases dois e tres. w e uma
largura pequena face a capacidade, por omissao um por cento. A energia solar
rejeitada quando a bateria esta cheia perde-se, nao se acumula.

A potencia de propulsao em voo nivelado obtem-se da polar da aeronave,
reutilizando o componente de aerodinamica, AeroComp, alimentado pelo CL de
equilibrio calculado em LevelFlightCLComp. A sustentacao equilibra o peso
exatamente, por construcao, por isso a montagem da fase nao tem restricao de
trajeto de load_factor. Dado o arrasto D de AeroComp, a potencia eletrica
necessaria para um empuxo igual ao arrasto (voo quase-estacionario, sem
aceleracao) obtem-se invertendo a relacao de PropulsionComp, T = eta_p P / v,
com T igual a D:

    P_propulsion = D v / eta_p

E a mesma fisica de PropulsionComp resolvida para a potencia em vez do empuxo,
porque aqui a causalidade e inversa: o controlo e a velocidade, o unico grau
de liberdade de voo, e nao a potencia eletrica. P_system_load e a carga
constante de sistema, avionica e payload, vinda do cenario.

O tempo t e a hora solar local, em horas decimais, alimentada diretamente pelo
tempo do Dymos quando a fase e montada com set_time_options(units="h",
targets=["t"]) e t_initial igual a zero a meia-noite, ver
src/phases/phase0_reproduce.py e src/phases/phase2_loiter_solar.py. A altura h
e a mesma entrada que o SolarPowerComp usa para a correcao de massa de ar por
altitude.

Fase tres, loiter tridimensional com pranchamento para o sol: acrescenta o
angulo de banco como controlo adicional e inclina panel_normal em
SolarPowerComp na direcao do sol ao longo da orbita, ver o gancho descrito em
src/physics/solar.py. Este ODE nao muda de estrutura; so panel_normal deixa de
ficar no valor por omissao vertical.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om

from src.physics.aero import AeroComp
from src.physics.solar import SolarPowerComp


def _clip_unit_interval(t):
    """Clipa a parte real de t a [0, 1], preservando a parte imaginaria dentro do intervalo.

    Mesmo papel de _clip_unit_real em src/physics/solar.py, mas para o
    intervalo [0, 1] do smoothstep de aceitacao de carga em vez de [-1, 1].
    Fora do intervalo a parte imaginaria e anulada, porque a funcao que usa
    este clip e constante nesses ramos e a derivada e zero por construcao.
    """
    t_real = np.real(t)
    if np.iscomplexobj(t):
        clipped_imag = np.where((t_real > 0.0) & (t_real < 1.0), t.imag, 0.0)
        return np.clip(t_real, 0.0, 1.0) + 1j * clipped_imag
    return np.clip(t_real, 0.0, 1.0)


class LevelFlightCLComp(om.ExplicitComponent):
    """CL de equilibrio de voo nivelado, sustentacao igual ao peso.

    CL = 2 m g / (rho v^2 S)

    Unico ponto do LoiterODE onde a velocidade determina o coeficiente
    de sustentacao. A jusante, AeroComp recebe este CL em vez de um
    controlo independente, e o load_factor resultante e exatamente um,
    por construcao, nao por restricao numerica.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("mass", types=float, desc="Massa da aeronave, em kg")
        self.options.declare("wing_area", types=float, desc="Area alar S, em m**2")
        self.options.declare("air_density", types=float, desc="Densidade do ar de referencia, em kg/m**3")
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")
        self.add_output(
            "CL", shape=(nn,), units=None, desc="Coeficiente de sustentacao de equilibrio de voo nivelado"
        )

        rows_cols = np.arange(nn)
        self.declare_partials("CL", "v", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        outputs["CL"] = 2.0 * m * g / (rho * S * v**2)

    def compute_partials(self, inputs, partials):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        partials["CL", "v"] = -4.0 * m * g / (rho * S * v**3)


class LoiterEnergyComp(om.ExplicitComponent):
    """Balanco de energia eletrica da bateria em loiter quase-estacionario.

    P_propulsion = D v / eta_p
    P_out = P_propulsion + P_system_load
    P_net = P_solar - P_out

    A descarga nunca e limitada. A carga trava de forma suave a medida que a
    energia da bateria E se aproxima da capacidade, pelo fator de aceitacao
    a(E), ver a nota de cabecalho do modulo:

    E_dot = P_net,           se P_net <= 0
    E_dot = P_net * a(E),    se P_net > 0

    P_net tambem sai diretamente, sem limitacao de carga, para alimentar um
    segundo estado de energia, a margem de energia liquida bruta. A Fase dois
    usa-o como objetivo suave em vez da propria energia da bateria E, que
    satura no teto de capacidade, ver a nota sobre o objetivo em
    src/phases/phase2_loiter_solar.py.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare(
            "propulsive_efficiency", types=float, desc="Eficiencia propulsiva agregada eta_p, adimensional"
        )
        self.options.declare(
            "system_load_power", types=float, desc="Carga constante de sistema, avionica e payload, em W"
        )
        self.options.declare(
            "battery_capacity_energy", types=float, desc="Capacidade da bateria, ja convertida em J"
        )
        self.options.declare(
            "charge_acceptance_width_fraction",
            types=float,
            default=0.01,
            desc="Largura w da transicao suave de carga, fracao da capacidade, adimensional",
        )

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("D", shape=(nn,), units="N", desc="Arrasto")
        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")
        self.add_input("P_solar", shape=(nn,), units="W", desc="Potencia eletrica solar recolhida")
        self.add_input("E", shape=(nn,), units="J", desc="Energia da bateria")

        self.add_output("P_out", shape=(nn,), units="W", desc="Potencia eletrica total consumida em voo")
        self.add_output("E_dot", shape=(nn,), units="W", desc="Derivada da energia da bateria, com teto de capacidade")
        self.add_output(
            "P_net", shape=(nn,), units="W", desc="Balanco de potencia liquido, sem qualquer limitacao de carga"
        )

        rows_cols = np.arange(nn)
        self.declare_partials("P_out", "D", rows=rows_cols, cols=rows_cols)
        self.declare_partials("P_out", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("E_dot", "D", rows=rows_cols, cols=rows_cols)
        self.declare_partials("E_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("E_dot", "P_solar", rows=rows_cols, cols=rows_cols)
        self.declare_partials("E_dot", "E", rows=rows_cols, cols=rows_cols)
        self.declare_partials("P_net", "D", rows=rows_cols, cols=rows_cols)
        self.declare_partials("P_net", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("P_net", "P_solar", rows=rows_cols, cols=rows_cols)

    def _charge_acceptance(self, E):
        """Fator de aceitacao de carga a(E) e a sua derivada da/dE.

        Smoothstep cubico: um para energia abaixo de E_capacidade menos a
        largura w, zero em E_capacidade e acima, com derivada continua nas duas
        fronteiras da transicao, t igual a zero e a um. t e clipado a [0, 1]
        pela parte real, ao estilo de _clip_unit_real em src/physics/solar.py,
        para a funcao ficar segura sob perturbacao complexa do complex step. A
        parte imaginaria de t so sobrevive dentro da propria transicao; fora
        dela a(E) e constante, um ou zero, e a derivada anula-se por
        construcao, -6 t (1 - t), em t igual a zero ou a um.
        """
        capacity = self.options["battery_capacity_energy"]
        width = self.options["charge_acceptance_width_fraction"] * capacity

        t = (E - (capacity - width)) / width
        t_clamped = _clip_unit_interval(t)

        a = 1.0 - t_clamped**2 * (3.0 - 2.0 * t_clamped)
        da_dE = -6.0 * t_clamped * (1.0 - t_clamped) / width

        return a, da_dE

    def compute(self, inputs, outputs):
        eta_p = self.options["propulsive_efficiency"]
        p_system = self.options["system_load_power"]

        D = inputs["D"]
        v = inputs["v"]
        P_solar = inputs["P_solar"]
        E = inputs["E"]

        P_propulsion = D * v / eta_p
        P_out = P_propulsion + p_system
        P_net = P_solar - P_out

        a, _ = self._charge_acceptance(E)
        # A condicao ramifica no sinal de P_net e nao no de a(E), por isso a
        # decisao usa a parte real, e compute() fica seguro sob perturbacao
        # complexa do complex step, ver o mesmo padrao em src/physics/solar.py.
        charging = np.real(P_net) > 0.0
        E_dot = np.where(charging, P_net * a, P_net)

        outputs["P_out"] = P_out
        outputs["E_dot"] = E_dot
        outputs["P_net"] = P_net

    def compute_partials(self, inputs, partials):
        eta_p = self.options["propulsive_efficiency"]

        D = inputs["D"]
        v = inputs["v"]
        P_solar = inputs["P_solar"]
        E = inputs["E"]

        p_system = self.options["system_load_power"]
        P_propulsion = D * v / eta_p
        P_out = P_propulsion + p_system
        P_net = P_solar - P_out

        a, da_dE = self._charge_acceptance(E)

        charging = P_net > 0.0

        dPout_dD = v / eta_p
        dPout_dv = D / eta_p

        partials["P_out", "D"] = dPout_dD
        partials["P_out", "v"] = dPout_dv

        partials["E_dot", "P_solar"] = np.where(charging, a, 1.0)
        partials["E_dot", "D"] = np.where(charging, -a * dPout_dD, -dPout_dD)
        partials["E_dot", "v"] = np.where(charging, -a * dPout_dv, -dPout_dv)
        partials["E_dot", "E"] = np.where(charging, P_net * da_dE, 0.0)

        partials["P_net", "P_solar"] = np.ones_like(P_solar)
        partials["P_net", "D"] = -dPout_dD
        partials["P_net", "v"] = -dPout_dv


class LoiterODE(om.Group):
    """Grupo ODE de loiter: aerodinamica, potencia solar e balanco de energia da bateria."""

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("mass", types=float, desc="Massa da aeronave, em kg")
        self.options.declare("wing_area", types=float, desc="Area alar S, em m**2")
        self.options.declare("cd0", types=float, desc="Arrasto parasita C_D0, adimensional")
        self.options.declare("induced_drag_factor_k", types=float, desc="Fator de arrasto induzido k, adimensional")
        self.options.declare("air_density", types=float, desc="Densidade do ar de referencia, em kg/m**3")
        self.options.declare(
            "propulsive_efficiency", types=float, desc="Eficiencia propulsiva agregada eta_p, adimensional"
        )
        self.options.declare(
            "system_load_power", types=float, desc="Carga constante de sistema, avionica e payload, em W"
        )
        self.options.declare(
            "battery_capacity_energy",
            types=float,
            desc="Capacidade da bateria, ja convertida de W*h para J pelo chamador",
        )
        self.options.declare(
            "charge_acceptance_width_fraction",
            types=float,
            default=0.01,
            desc="Largura da transicao suave de carga perto da capacidade, fracao da capacidade",
        )
        self.options.declare("panel_area", types=float, desc="Area de paineis solares, em m**2")
        self.options.declare(
            "harvest_efficiency", types=float, desc="Eficiencia da cadeia de recolha solar, adimensional"
        )
        self.options.declare("day_of_year", types=(int, float), desc="Dia do ano do cenario, 1 a 366")
        self.options.declare("latitude", types=float, desc="Latitude do cenario, em graus")
        self.options.declare("linke_turbidity", types=float, desc="Turbidez de Linke TLK, adimensional")
        self.options.declare(
            "clearness_index",
            types=float,
            default=1.0,
            desc="Indice de ceu limpo climatologico kc, adimensional, 1 para ceu limpo",
        )
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_subsystem(
            "level_flight",
            LevelFlightCLComp(
                num_nodes=nn,
                mass=self.options["mass"],
                wing_area=self.options["wing_area"],
                air_density=self.options["air_density"],
                gravity=self.options["gravity"],
            ),
            promotes_inputs=["v"],
            promotes_outputs=["CL"],
        )

        self.add_subsystem(
            "aero",
            AeroComp(
                num_nodes=nn,
                wing_area=self.options["wing_area"],
                cd0=self.options["cd0"],
                induced_drag_factor_k=self.options["induced_drag_factor_k"],
                air_density=self.options["air_density"],
                mass=self.options["mass"],
                gravity=self.options["gravity"],
            ),
            promotes_inputs=["v", "CL"],
            promotes_outputs=["L", "D", "CD", "load_factor"],
        )

        self.add_subsystem(
            "solar",
            SolarPowerComp(
                num_nodes=nn,
                day_of_year=self.options["day_of_year"],
                latitude=self.options["latitude"],
                linke_turbidity=self.options["linke_turbidity"],
                clearness_index=self.options["clearness_index"],
                panel_area=self.options["panel_area"],
                harvest_efficiency=self.options["harvest_efficiency"],
            ),
            promotes_inputs=["t", "h"],
            promotes_outputs=["P_solar", "solar_elevation", "solar_irradiance"],
        )
        # panel_normal fica no valor por omissao vertical, painel horizontal
        # das Fases zero e dois, ver a nota de gancho para a Fase tres em
        # src/physics/solar.py.

        self.add_subsystem(
            "energy_balance",
            LoiterEnergyComp(
                num_nodes=nn,
                propulsive_efficiency=self.options["propulsive_efficiency"],
                system_load_power=self.options["system_load_power"],
                battery_capacity_energy=self.options["battery_capacity_energy"],
                charge_acceptance_width_fraction=self.options["charge_acceptance_width_fraction"],
            ),
            promotes_inputs=["D", "v", "P_solar", "E"],
            promotes_outputs=["P_out", "E_dot", "P_net"],
        )

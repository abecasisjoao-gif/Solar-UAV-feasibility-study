"""ODE de loiter tridimensional, usado pela Fase tres, pranchamento assimetrico para o sol.

Distinto do LoiterODE bidimensional de src/ode/loiter_ode.py, usado pelas
Fases zero e dois, onde o painel e horizontal e nao ha dinamica de posicao ao
longo da orbita. Aqui a aeronave descreve uma volta coordenada, com o angulo
de pranchamento phi como controlo adicional, e o painel solar, montado na asa,
inclina-se com phi na direcao do interior da volta, ver src/physics/solar.py,
panel_normal_vector e PanelNormalComp.

Estados: posicao horizontal x e y, rumo psi, e energia da bateria E.
Controlos: angulo de pranchamento phi e velocidade v. Voo nivelado, com angulo
de trajetoria gamma aproximadamente zero como no loiter da Fase dois, mas
agora com volta:

    x_dot = v cos(psi)
    y_dot = v sin(psi)
    psi_dot = g tan(phi) / v                              (volta coordenada)
    E_dot = P_solar(phi, psi, sol) - P_out(v, phi)         (com o teto de bateria da Fase dois)

Fator de carga e coeficiente de sustentacao de volta:

Numa volta coordenada o fator de carga e n = 1 / cos(phi), e a sustentacao tem
de suportar n vezes o peso. BankedFlightCLComp generaliza LevelFlightCLComp de
src/ode/loiter_ode.py, o CL de equilibrio de voo nivelado,
CL_nivelado = 2 m g / (rho v^2 S), multiplicando-o por esse mesmo n:

    CL = 2 m g / (rho S v^2 cos(phi))

O CL alimenta o mesmo AeroComp de src/physics/aero.py, sem alteracoes. A
sustentacao L = 0.5 rho v^2 S CL passa a igualar n vezes o peso por
construcao, load_factor = L / (m g) = n = 1 / cos(phi), como numa volta
coordenada. O arrasto induzido, dentro de CD = CD0 + k CL^2, sobe com CL ao
quadrado, ou seja com n ao quadrado: e o custo de propulsao do pranchamento da
Fase tres. Para phi igual a zero, CL reduz-se a CL_nivelado, o caso da Fase
dois.

O resto da cadeia de energia, potencia solar e balanco de energia da bateria
com o teto suave de capacidade, reutiliza SolarPowerComp e LoiterEnergyComp sem
alteracoes, como no LoiterODE bidimensional, ver a nota de cabecalho desse
modulo. A unica diferenca e que panel_normal deixa de ficar no valor por
omissao vertical e vem de PanelNormalComp, alimentado pelos controlos phi e psi
deste ODE.

t e a hora solar local, em horas decimais, mas na Fase tres fica fixa como
parametro de cenario, um instante do dia representativo, e nao avanca com o
tempo do Dymos como nas Fases zero e dois. Uma volta de loiter demora segundos
a poucos minutos, muito menos do que o necessario para a posicao do sol mudar
de forma apreciavel, ver a nota de cabecalho de
src/phases/phase3_loiter_3d.py. h e a altura de loiter, tambem um parametro
de cenario fixo, como na Fase dois.

Zona de vigilancia, orbita de forma livre: ZoneDistanceComp calcula o
quadrado da distancia ao centro da zona, x ao quadrado mais y ao quadrado, que
a Fase tres usa como restricao de trajeto. A aeronave tem de se manter dentro
do circulo de raio loiter.radius_r_loiter, mas a forma exata da orbita nesse
circulo fica livre, sem restricao de raio constante, ver a nota de cabecalho
de src/phases/phase3_loiter_3d.py.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om

from src.physics.aero import AeroComp
from src.physics.solar import PanelNormalComp, SolarPowerComp
from src.ode.loiter_ode import LoiterEnergyComp


class BankedFlightCLComp(om.ExplicitComponent):
    """CL de equilibrio de uma volta coordenada, sustentacao igual a n vezes o peso, n = 1 / cos(phi).

    CL = 2 m g / (rho S v^2 cos(phi))

    Generaliza LevelFlightCLComp de src/ode/loiter_ode.py, que e o caso
    particular phi igual a zero. O load_factor a jusante, em AeroComp, e
    exatamente 1 / cos(phi) por construcao, nao por restricao numerica, como o
    voo nivelado exato da Fase dois.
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
        self.add_input("phi", shape=(nn,), units="rad", desc="Angulo de pranchamento")
        self.add_output(
            "CL", shape=(nn,), units=None, desc="Coeficiente de sustentacao de equilibrio da volta coordenada"
        )

        rows_cols = np.arange(nn)
        self.declare_partials("CL", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("CL", "phi", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        phi = inputs["phi"]
        outputs["CL"] = 2.0 * m * g / (rho * S * v**2 * np.cos(phi))

    def compute_partials(self, inputs, partials):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        phi = inputs["phi"]
        cos_phi = np.cos(phi)

        partials["CL", "v"] = -4.0 * m * g / (rho * S * v**3 * cos_phi)
        partials["CL", "phi"] = 2.0 * m * g * np.sin(phi) / (rho * S * v**2 * cos_phi**2)


class ZoneDistanceComp(om.ExplicitComponent):
    """Distancia ao quadrado entre a aeronave e o centro da zona de vigilancia, x**2 + y**2.

    Usada pela Fase tres como restricao de trajeto de zona, ver a nota de
    cabecalho de src/phases/phase3_loiter_3d.py. A orbita pode tomar qualquer
    forma dentro do circulo de raio loiter.radius_r_loiter, apertando a curva
    de um lado e alargando do outro, em vez de presa a um raio fixo. Usa-se o
    quadrado da distancia e nao a distancia, para evitar a derivada singular da
    raiz quadrada na origem, onde a orbita comeca e acaba.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("x", shape=(nn,), units="m", desc="Posicao horizontal x")
        self.add_input("y", shape=(nn,), units="m", desc="Posicao horizontal y")
        self.add_output(
            "radius_sq", shape=(nn,), units="m**2", desc="Distancia ao quadrado ao centro da zona de vigilancia"
        )

        rows_cols = np.arange(nn)
        self.declare_partials("radius_sq", "x", rows=rows_cols, cols=rows_cols)
        self.declare_partials("radius_sq", "y", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        outputs["radius_sq"] = inputs["x"] ** 2 + inputs["y"] ** 2

    def compute_partials(self, inputs, partials):
        partials["radius_sq", "x"] = 2.0 * inputs["x"]
        partials["radius_sq", "y"] = 2.0 * inputs["y"]


class Kinematics3DComp(om.ExplicitComponent):
    """Cinematica horizontal da volta coordenada: posicao x, y e taxa de variacao do rumo psi.

    x_dot = v cos(psi)
    y_dot = v sin(psi)
    psi_dot = g tan(phi) / v

    A ultima e a relacao classica da volta coordenada: o angulo de
    pranchamento phi determina a taxa de guinada para uma dada velocidade. Voo
    nivelado, com angulo de trajetoria gamma aproximadamente zero, ver a nota
    de cabecalho do modulo.
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")
        self.add_input("psi", shape=(nn,), units="rad", desc="Rumo da aeronave")
        self.add_input("phi", shape=(nn,), units="rad", desc="Angulo de pranchamento")

        self.add_output("x_dot", shape=(nn,), units="m/s", desc="Taxa de variacao da posicao horizontal x")
        self.add_output("y_dot", shape=(nn,), units="m/s", desc="Taxa de variacao da posicao horizontal y")
        self.add_output("psi_dot", shape=(nn,), units="rad/s", desc="Taxa de variacao do rumo, volta coordenada")

        rows_cols = np.arange(nn)
        self.declare_partials("x_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("x_dot", "psi", rows=rows_cols, cols=rows_cols)
        self.declare_partials("y_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("y_dot", "psi", rows=rows_cols, cols=rows_cols)
        self.declare_partials("psi_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("psi_dot", "phi", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        g = self.options["gravity"]
        v = inputs["v"]
        psi = inputs["psi"]
        phi = inputs["phi"]

        outputs["x_dot"] = v * np.cos(psi)
        outputs["y_dot"] = v * np.sin(psi)
        outputs["psi_dot"] = g * np.tan(phi) / v

    def compute_partials(self, inputs, partials):
        g = self.options["gravity"]
        v = inputs["v"]
        psi = inputs["psi"]
        phi = inputs["phi"]

        partials["x_dot", "v"] = np.cos(psi)
        partials["x_dot", "psi"] = -v * np.sin(psi)
        partials["y_dot", "v"] = np.sin(psi)
        partials["y_dot", "psi"] = v * np.cos(psi)
        partials["psi_dot", "v"] = -g * np.tan(phi) / v**2
        partials["psi_dot", "phi"] = g / (v * np.cos(phi) ** 2)


class Loiter3DODE(om.Group):
    """Grupo ODE de loiter tridimensional: cinematica, volta coordenada, painel inclinado e energia."""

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
            "banked_flight",
            BankedFlightCLComp(
                num_nodes=nn,
                mass=self.options["mass"],
                wing_area=self.options["wing_area"],
                air_density=self.options["air_density"],
                gravity=self.options["gravity"],
            ),
            promotes_inputs=["v", "phi"],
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
            "panel_normal",
            PanelNormalComp(num_nodes=nn),
            promotes_inputs=["phi", "psi"],
            promotes_outputs=["panel_normal"],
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
            promotes_inputs=["t", "h", "panel_normal"],
            promotes_outputs=["P_solar", "solar_elevation", "solar_irradiance"],
        )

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

        self.add_subsystem(
            "kinematics",
            Kinematics3DComp(num_nodes=nn, gravity=self.options["gravity"]),
            promotes_inputs=["v", "psi", "phi"],
            promotes_outputs=["x_dot", "y_dot", "psi_dot"],
        )

        self.add_subsystem(
            "zone_distance",
            ZoneDistanceComp(num_nodes=nn),
            promotes_inputs=["x", "y"],
            promotes_outputs=["radius_sq"],
        )

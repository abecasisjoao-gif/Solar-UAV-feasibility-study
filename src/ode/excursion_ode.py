"""ODE da Fase um, excursao em plano vertical.

Junta os componentes de fisica puros, aerodinamica e propulsao, com a
dinamica de ponto-massa em plano vertical, e forma o sistema de equacoes
diferenciais que o Dymos transcreve por colocacao direta.

Estados: x (posicao horizontal, m), h (altura, m), v (velocidade
aerodinamica, m/s), gamma (angulo de trajetoria, rad), E (energia da
bateria, J).
Controlos: CL (coeficiente de sustentacao, adimensional), P (potencia
eletrica, W).

x_dot = v cos(gamma)
h_dot = v sin(gamma)
v_dot = (T - D) / m - g sin(gamma)
gamma_dot = (L - m g cos(gamma)) / (m v)
E_dot = -P

Este componente e agnostico a aeronave: massa, area alar, coeficientes
aerodinamicos, densidade do ar de referencia e eficiencia propulsiva entram
como opcoes, preenchidas a partir do YAML de aeronave ao montar o problema em
src/phases/phase1_excursion.py.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om

from src.physics.aero import AeroComp
from src.physics.propulsion import PropulsionComp


class FlightDynamicsComp2D(om.ExplicitComponent):
    """Dinamica de ponto-massa em plano vertical.

    x_dot = v cos(gamma)
    h_dot = v sin(gamma)
    v_dot = (T - D) / m - g sin(gamma)
    gamma_dot = (L - m g cos(gamma)) / (m v)
    E_dot = -P
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("mass", types=float, desc="Massa da aeronave, em kg")
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")
        self.add_input("gamma", shape=(nn,), units="rad", desc="Angulo de trajetoria")
        self.add_input("L", shape=(nn,), units="N", desc="Sustentacao")
        self.add_input("D", shape=(nn,), units="N", desc="Arrasto")
        self.add_input("T", shape=(nn,), units="N", desc="Empuxo")
        self.add_input("P", shape=(nn,), units="W", desc="Potencia eletrica")

        self.add_output("x_dot", shape=(nn,), units="m/s", desc="Derivada da posicao horizontal")
        self.add_output("h_dot", shape=(nn,), units="m/s", desc="Derivada da altura")
        self.add_output("v_dot", shape=(nn,), units="m/s**2", desc="Derivada da velocidade aerodinamica")
        self.add_output("gamma_dot", shape=(nn,), units="rad/s", desc="Derivada do angulo de trajetoria")
        self.add_output("E_dot", shape=(nn,), units="W", desc="Derivada da energia da bateria")

        rows_cols = np.arange(nn)
        self.declare_partials("x_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("x_dot", "gamma", rows=rows_cols, cols=rows_cols)

        self.declare_partials("h_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("h_dot", "gamma", rows=rows_cols, cols=rows_cols)

        self.declare_partials("v_dot", "T", rows=rows_cols, cols=rows_cols)
        self.declare_partials("v_dot", "D", rows=rows_cols, cols=rows_cols)
        self.declare_partials("v_dot", "gamma", rows=rows_cols, cols=rows_cols)

        self.declare_partials("gamma_dot", "L", rows=rows_cols, cols=rows_cols)
        self.declare_partials("gamma_dot", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("gamma_dot", "gamma", rows=rows_cols, cols=rows_cols)

        self.declare_partials("E_dot", "P", rows=rows_cols, cols=rows_cols, val=-1.0)

    def compute(self, inputs, outputs):
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        gamma = inputs["gamma"]
        L = inputs["L"]
        D = inputs["D"]
        T = inputs["T"]
        P = inputs["P"]

        cos_g = np.cos(gamma)
        sin_g = np.sin(gamma)

        outputs["x_dot"] = v * cos_g
        outputs["h_dot"] = v * sin_g
        outputs["v_dot"] = (T - D) / m - g * sin_g
        outputs["gamma_dot"] = (L - m * g * cos_g) / (m * v)
        outputs["E_dot"] = -P

    def compute_partials(self, inputs, partials):
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        gamma = inputs["gamma"]
        L = inputs["L"]

        cos_g = np.cos(gamma)
        sin_g = np.sin(gamma)

        partials["x_dot", "v"] = cos_g
        partials["x_dot", "gamma"] = -v * sin_g

        partials["h_dot", "v"] = sin_g
        partials["h_dot", "gamma"] = v * cos_g

        partials["v_dot", "T"] = 1.0 / m
        partials["v_dot", "D"] = -1.0 / m
        partials["v_dot", "gamma"] = -g * cos_g

        partials["gamma_dot", "L"] = 1.0 / (m * v)
        partials["gamma_dot", "gamma"] = g * sin_g / v
        partials["gamma_dot", "v"] = -(L - m * g * cos_g) / (m * v**2)


class ExcursionODE(om.Group):
    """Grupo ODE da Fase um: aerodinamica, propulsao e dinamica de ponto-massa em plano vertical."""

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
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]
        mass = self.options["mass"]
        gravity = self.options["gravity"]

        self.add_subsystem(
            "aero",
            AeroComp(
                num_nodes=nn,
                wing_area=self.options["wing_area"],
                cd0=self.options["cd0"],
                induced_drag_factor_k=self.options["induced_drag_factor_k"],
                air_density=self.options["air_density"],
                mass=mass,
                gravity=gravity,
            ),
            promotes_inputs=["v", "CL"],
            promotes_outputs=["L", "D", "CD", "load_factor"],
        )

        self.add_subsystem(
            "propulsion",
            PropulsionComp(num_nodes=nn, propulsive_efficiency=self.options["propulsive_efficiency"]),
            promotes_inputs=["P", "v"],
            promotes_outputs=["T"],
        )

        self.add_subsystem(
            "dynamics",
            FlightDynamicsComp2D(num_nodes=nn, mass=mass, gravity=gravity),
            promotes_inputs=["v", "gamma", "L", "D", "T", "P"],
            promotes_outputs=["x_dot", "h_dot", "v_dot", "gamma_dot", "E_dot"],
        )

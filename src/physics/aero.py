"""Componente aerodinamico de ponto-massa.

Calcula a sustentacao, o arrasto e o fator de carga a partir da
velocidade aerodinamica e do coeficiente de sustentacao. E um componente
OpenMDAO puro, agnostico a aeronave: os coeficientes concretos, area
alar, arrasto parasita, fator de arrasto induzido, densidade do ar de
referencia e massa, entram como opcoes do componente, preenchidas a
partir do ficheiro YAML de aeronave ao montar o problema. O componente
em si nao conhece o nome de nenhuma aeronave.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om


class AeroComp(om.ExplicitComponent):
    """Sustentacao, arrasto e fator de carga de um modelo de ponto-massa.

    L = 0.5 rho v^2 S C_L
    D = 0.5 rho v^2 S C_D
    C_D = C_D0 + k C_L^2
    n = L / (m g)
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare("wing_area", types=float, desc="Area alar S, em m**2")
        self.options.declare("cd0", types=float, desc="Arrasto parasita C_D0, adimensional")
        self.options.declare("induced_drag_factor_k", types=float, desc="Fator de arrasto induzido k, adimensional")
        self.options.declare("air_density", types=float, desc="Densidade do ar de referencia, em kg/m**3")
        self.options.declare("mass", types=float, desc="Massa da aeronave, em kg")
        self.options.declare("gravity", types=float, default=9.80665, desc="Aceleracao da gravidade, em m/s**2")

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")
        self.add_input("CL", shape=(nn,), units=None, desc="Coeficiente de sustentacao")

        self.add_output("L", shape=(nn,), units="N", desc="Sustentacao")
        self.add_output("D", shape=(nn,), units="N", desc="Arrasto")
        self.add_output("CD", shape=(nn,), units=None, desc="Coeficiente de arrasto")
        self.add_output("load_factor", shape=(nn,), units=None, desc="Fator de carga n = L / (m g)")

        rows_cols = np.arange(nn)
        self.declare_partials("L", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("L", "CL", rows=rows_cols, cols=rows_cols)
        self.declare_partials("D", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("D", "CL", rows=rows_cols, cols=rows_cols)
        self.declare_partials("CD", "CL", rows=rows_cols, cols=rows_cols)
        self.declare_partials("load_factor", "v", rows=rows_cols, cols=rows_cols)
        self.declare_partials("load_factor", "CL", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        cd0 = self.options["cd0"]
        k = self.options["induced_drag_factor_k"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        CL = inputs["CL"]

        CD = cd0 + k * CL**2
        L = 0.5 * rho * v**2 * S * CL
        D = 0.5 * rho * v**2 * S * CD

        outputs["CD"] = CD
        outputs["L"] = L
        outputs["D"] = D
        outputs["load_factor"] = L / (m * g)

    def compute_partials(self, inputs, partials):
        rho = self.options["air_density"]
        S = self.options["wing_area"]
        k = self.options["induced_drag_factor_k"]
        cd0 = self.options["cd0"]
        m = self.options["mass"]
        g = self.options["gravity"]

        v = inputs["v"]
        CL = inputs["CL"]
        CD = cd0 + k * CL**2

        dL_dv = rho * S * CL * v
        dL_dCL = 0.5 * rho * S * v**2
        dCD_dCL = 2.0 * k * CL
        dD_dv = rho * S * CD * v
        dD_dCL = 0.5 * rho * S * v**2 * dCD_dCL

        partials["L", "v"] = dL_dv
        partials["L", "CL"] = dL_dCL
        partials["D", "v"] = dD_dv
        partials["D", "CL"] = dD_dCL
        partials["CD", "CL"] = dCD_dCL
        partials["load_factor", "v"] = dL_dv / (m * g)
        partials["load_factor", "CL"] = dL_dCL / (m * g)

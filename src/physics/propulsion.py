"""Componente de propulsao.

Converte a potencia eletrica em empuxo, atraves de uma eficiencia
propulsiva agregada constante. E um componente OpenMDAO puro, agnostico
a aeronave: a eficiencia propulsiva entra como opcao do componente,
preenchida a partir do ficheiro YAML de aeronave ao montar o problema.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om


class PropulsionComp(om.ExplicitComponent):
    """Empuxo produzido a partir da potencia eletrica.

    T = eta_p P / v
    """

    def initialize(self):
        self.options.declare("num_nodes", types=int)
        self.options.declare(
            "propulsive_efficiency", types=float, desc="Eficiencia propulsiva agregada eta_p, adimensional"
        )

    def setup(self):
        nn = self.options["num_nodes"]

        self.add_input("P", shape=(nn,), units="W", desc="Potencia eletrica")
        self.add_input("v", shape=(nn,), units="m/s", desc="Velocidade aerodinamica")

        self.add_output("T", shape=(nn,), units="N", desc="Empuxo")

        rows_cols = np.arange(nn)
        self.declare_partials("T", "P", rows=rows_cols, cols=rows_cols)
        self.declare_partials("T", "v", rows=rows_cols, cols=rows_cols)

    def compute(self, inputs, outputs):
        eta_p = self.options["propulsive_efficiency"]
        P = inputs["P"]
        v = inputs["v"]
        outputs["T"] = eta_p * P / v

    def compute_partials(self, inputs, partials):
        eta_p = self.options["propulsive_efficiency"]
        P = inputs["P"]
        v = inputs["v"]
        partials["T", "P"] = eta_p / v
        partials["T", "v"] = -eta_p * P / v**2

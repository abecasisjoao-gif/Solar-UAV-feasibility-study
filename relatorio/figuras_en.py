"""Gera as figuras do relatorio em ingles, em relatorio/figuras_en/.

Corre as mesmas ferramentas e traduz o texto das figuras no momento de
gravar. A Fase tres precisa de pyOptSparse com IPOPT.

    python relatorio/figuras_en.py
"""
import importlib
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "relatorio" / "figuras_en"

# Substituicoes por ordem: as frases longas antes das curtas.
TRANSLATIONS = [
    ("Perfil diario de irradiancia, ceu limpo", "Daily irradiance profile, clear sky"),
    ("Irradiancia global", "Global irradiance"),
    ("Perfil diario de energia", "Daily energy profile"),
    ("Reserva minima", "Minimum reserve"),
    ("Energia ao longo da volta otimizada", "Energy along the optimized turn"),
    ("Energia da bateria, a re-subida e o custo dominante", "Battery energy, the return climb dominates"),
    ("Energia da bateria", "Battery energy"),
    ("Trajetoria da excursao, integracao para a frente", "Excursion trajectory, forward integration"),
    ("Trajetoria da excursao", "Excursion trajectory"),
    ("Excursao,", "Excursion,"),
    ("Distancia ao loiter", "Distance to loiter"),
    ("Altura", "Height"),
    ("Perfil de potencia", "Power profile"),
    ("Potencia eletrica", "Electrical power"),
    ("Velocidade aerodinamica", "Airspeed"),
    ("Angulo de trajetoria", "Flight path angle"),
    ("Fase dois, loiter solar otimizado", "Phase two, optimized solar loiter"),
    ("Energia real, ceu limpo", "Battery energy, clear sky"),
    ("Margem bruta, sem teto, ceu limpo", "Gross margin, no cap, clear sky"),
    ("Energia real, ceu real", "Battery energy, real sky"),
    ("Controlos otimizados, ceu limpo", "Optimized controls, clear sky"),
    ("Hora solar local", "Local solar time"),
    ("Hora solar", "Solar time"),
    ("Angulo de pranchamento", "Bank angle"),
    ("Fase tres, perfil de pranchamento otimo", "Phase three, optimal bank profile"),
    ("Sol baixo", "Low sun"),
    ("Sol alto", "High sun"),
    ("sol baixo", "low sun"),
    ("sol alto", "high sun"),
    ("Compromisso de dimensionamento da bateria", "Battery sizing trade-off"),
    ("otimo de canto", "corner optimum"),
    ("otimo interior", "interior optimum"),
    ("Infazivel, massa ou lift off", "Infeasible, mass or lift-off"),
    ("Fazivel", "Feasible"),
    ("Tamanho otimo constrangido", "Best feasible size"),
    ("Capacidade da bateria", "Battery capacity"),
    ("Capacidade de excursoes noturnas", "Night excursion capacity"),
    ("Margem de persistencia diaria", "Persistence margin"),
    ("Margem de persistencia", "Persistence margin"),
    ("Massa maxima de descolagem", "Maximum takeoff mass"),
    ("Massa total", "Total mass"),
    ("Excursoes noturnas", "Night excursions"),
    ("[numero]", "[count]"),
    ("Compromisso do tempo de resposta", "Response time trade-off"),
    ("cenario", "scenario"),
    ("Tempo de resposta em funcao do raio, a velocidade de dash nominal", "Response time against radius, nominal dash"),
    ("Tempo de resposta", "Response time"),
    ("Velocidade de dash", "Dash speed"),
    ("Raio de excursao", "Excursion radius"),
    ("Bloco C, cobertura ponderada por risco", "Block C, burned-area coverage"),
    ("Risco de incendio normalizado", "Smoothed burned-area density (normalized)"),
    ("zonas", "zones"),
    ("risco coberto", "burned area covered"),
    ("[graus]", "[deg]"),
    ("graus", "deg"),
    ("Bloco B, guiamento energetico-consciente", "Block B, energy-aware guidance"),
    ("kc previsto", "forecast kc"),
    ("previsto", "forecast"),
    ("previsao", "forecast"),
    ("real", "actual"),
    ("laco fechado", "closed loop"),
    ("laco_fechado", "closed loop"),
    ("v fixa", "fixed v"),
    ("velocidade fixa", "fixed speed"),
    ("velocidade_fixa", "fixed speed"),
    ("melhor v constante", "best constant v"),
    ("offline melhor v", "offline best v"),
    ("reserva", "reserve"),
    ("Velocidade de loiter", "Loiter speed"),
    ("Velocidade", "Speed"),
    ("Tempo", "Time"),
]


def translate(text: str) -> str:
    for pt, en in TRANSLATIONS:
        text = re.sub(re.escape(pt) if pt != "real" else r"\breal\b", en, text)
    return text


# nome da figura -> (modulo, argumentos, png gravado pela ferramenta)
FIGURES = {
    "fase0": ("src.run", "--aircraft leeuav --scenario validacao_parada --phase 0", "irradiancia_e_energia.png"),
    "fase1": ("src.run", "--aircraft atlantiksolar --scenario excursao_base --phase 1", "trajetoria_e_potencia.png"),
    "fase2": ("src.run", "--aircraft atlantiksolar --scenario loiter_verao --phase 2", "energia_e_controlos.png"),
    "fase3": ("src.run", "--aircraft atlantiksolar --scenario loiter_verao --phase 3", "pranchamento_e_energia.png"),
    "forward": ("src.sim.excursion_forward", "--aircraft atlantiksolar --scenario excursao_base --reproduce-phase1",
                "trajetoria_forward.png"),
    "bateria": ("src.sim.battery_sizing",
                "--aircraft atlantiksolar --scenario loiter_verao --num-points 40 --min-factor 0.15 --max-factor 1.5",
                "dimensionamento_bateria.png"),
    "resposta": ("src.sim.response_time", "--aircraft atlantiksolar --scenario excursao_base", "tempo_resposta.png"),
    "cobertura": ("src.sim.coverage",
                  "--aircraft atlantiksolar --scenario excursao_base --risk portugal_icnf_areaardida",
                  "mapa_cobertura.png"),
    "guiamento": ("src.sim.guidance_policy",
                  "--aircraft atlantiksolar --scenario equinocio_marco --forecast-kc 1.0 --actual-kc 0.21",
                  "guiamento.png"),
}


def main(names) -> None:
    OUT.mkdir(exist_ok=True)
    original = Figure.savefig
    for name in names or FIGURES:
        module, args, png = FIGURES[name]

        def savefig(fig, path, *a, _name=name, _png=png, **kw):
            if Path(path).name != _png:
                return original(fig, path, *a, **kw)
            fig.canvas.draw()
            for artist in fig.findobj(Text):
                artist.set_text(translate(artist.get_text()))
            return original(fig, OUT / f"{_name}.png", *a, **kw)

        Figure.savefig = savefig
        try:
            if module == "src.run":
                # src.run so le sys.argv
                sys.argv = [module, *args.split()]
                importlib.import_module(module).run()
            else:
                importlib.import_module(module).main(args.split())
        finally:
            Figure.savefig = original
            plt.close("all")
        if not (OUT / f"{name}.png").exists():
            raise RuntimeError(f"figura {name} nao gerada")


if __name__ == "__main__":
    main(sys.argv[1:])

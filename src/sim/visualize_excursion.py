"""Visualizador em matplotlib da trajetoria da excursao integrada para a frente.

Consome diretamente o dicionario devolvido por
src/sim/excursion_forward.simulate_excursion ou
simulate_from_phase1_solution: "t", "x", "h", "v", "gamma", "E", "P",
"distance_to_loiter". Painel principal, altura em funcao da distancia
ao loiter, ver a nota sobre x, distancia percorrida, nao posicao com
sinal, em docs/formulacao_excursao.md. Paineis secundarios, velocidade,
angulo de trajetoria, energia da bateria e potencia eletrica ao longo
do tempo, onde a re-subida de regresso aparece como o custo de energia
dominante, tal como no criterio de saida da Fase um.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_excursion(result: dict, aircraft_name: str, output_path) -> Path:
    """Desenha a figura multi-painel da trajetoria e guarda-a em output_path.

    Painel principal, no topo, a ocupar as duas colunas: altura contra
    distancia ao loiter, mostrando a descida ate a observacao e a
    re-subida de regresso. Abaixo, quatro paineis secundarios em duas
    linhas: velocidade e angulo de trajetoria, energia da bateria e
    potencia eletrica, todos em funcao do tempo.
    """
    output_path = Path(output_path)

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1.0, 1.0])
    ax_traj = fig.add_subplot(gs[0, :])
    ax_v = fig.add_subplot(gs[1, 0])
    ax_gamma = fig.add_subplot(gs[1, 1])
    ax_energy = fig.add_subplot(gs[2, 0])
    ax_power = fig.add_subplot(gs[2, 1])

    ax_traj.plot(result["distance_to_loiter"], result["h"], color="tab:blue")
    ax_traj.set_xlabel("Distancia ao loiter [m]")
    ax_traj.set_ylabel("Altura [m]")
    ax_traj.set_title(f"Trajetoria da excursao, integracao para a frente, {aircraft_name}")
    ax_traj.grid(True)

    ax_v.plot(result["t"], result["v"], color="tab:orange")
    ax_v.set_xlabel("Tempo [s]")
    ax_v.set_ylabel("Velocidade [m/s]")
    ax_v.set_title("Velocidade aerodinamica")
    ax_v.grid(True)

    ax_gamma.plot(result["t"], np.degrees(result["gamma"]), color="tab:green")
    ax_gamma.set_xlabel("Tempo [s]")
    ax_gamma.set_ylabel("Angulo de trajetoria [graus]")
    ax_gamma.set_title("Angulo de trajetoria")
    ax_gamma.grid(True)

    ax_energy.plot(result["t"], result["E"], color="tab:red")
    ax_energy.set_xlabel("Tempo [s]")
    ax_energy.set_ylabel("Energia da bateria [J]")
    ax_energy.set_title("Energia da bateria, a re-subida e o custo dominante")
    ax_energy.grid(True)

    ax_power.plot(result["t"], result["P"], color="tab:purple")
    ax_power.set_xlabel("Tempo [s]")
    ax_power.set_ylabel("Potencia eletrica [W]")
    ax_power.set_title("Perfil de potencia")
    ax_power.grid(True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def animate_excursion(result: dict, aircraft_name: str, output_path, fps: int = 30) -> Path:
    """Animacao opcional do drone a percorrer a trajetoria h(x), guardada como GIF.

    Usa o escritor Pillow do matplotlib, sem depender de ffmpeg
    instalado a parte. E opcional: o resultado
    principal desta tarefa e a figura estatica multi-painel de
    plot_excursion.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    output_path = Path(output_path)
    x = result["distance_to_loiter"]
    h = result["h"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, h, color="tab:gray", alpha=0.5, linewidth=1.0)
    point, = ax.plot([], [], "o", color="tab:blue", markersize=8)
    ax.set_xlabel("Distancia ao loiter [m]")
    ax.set_ylabel("Altura [m]")
    ax.set_title(f"Excursao, {aircraft_name}")
    ax.grid(True)

    def update(frame):
        point.set_data([x[frame]], [h[frame]])
        return (point,)

    anim = FuncAnimation(fig, update, frames=len(x), interval=1000.0 / fps, blit=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return output_path

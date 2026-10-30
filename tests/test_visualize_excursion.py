"""Teste de fumo do visualizador da trajetoria da excursao integrada para a frente.

Nao verifica o conteudo visual da figura, apenas que a funcao corre sem
erros sobre um resultado de simulacao valido e escreve o ficheiro
esperado, ver src/sim/visualize_excursion.py.
"""
from pathlib import Path

from src.io import params
from src.sim import excursion_forward, visualize_excursion

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"


def test_plot_excursion_writes_png(tmp_path):
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_PATH)
    result = excursion_forward.simulate_excursion(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", n_report=50
    )

    output_path = tmp_path / "trajetoria.png"
    returned_path = visualize_excursion.plot_excursion(result, "AeronaveTeste", output_path)

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_animate_excursion_writes_gif(tmp_path):
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_PATH)
    result = excursion_forward.simulate_excursion(
        aircraft_params, scenario_params, aircraft_name="AeronaveTeste", n_report=15
    )

    output_path = tmp_path / "animacao.gif"
    returned_path = visualize_excursion.animate_excursion(result, "AeronaveTeste", output_path, fps=10)

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0

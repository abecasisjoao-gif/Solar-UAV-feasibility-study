"""Testes de montagem e convergencia da Fase tres, loiter tridimensional com pranchamento assimetrico.

Usa o ficheiro sintetico de aeronave e o cenario sintetico de
tests/fixtures/, o mesmo padrao das Fases um e dois, com um raio de
loiter apertado, loiter.radius_r_loiter, para que o pranchamento de
referencia tenha folga suficiente acima e abaixo para o perfil otimo se
poder moldar, ver a nota de cabecalho de src/phases/phase3_loiter_3d.py.
Esse mesmo raio e agora tambem o raio da zona de vigilancia que confina a
orbita de forma livre, ver a nota de cabecalho do modulo.

O driver e o pyOptSparseDriver com IPOPT, por omissao trocavel desta fase,
ver build_driver em src/run.py: a orbita de forma livre e muito nao linear
e o SLSQP nao chega.

O teste central da Fase tres e correr duas
posicoes do sol, uma baixa e uma alta, confirmar convergencia do IPOPT
nas duas, e confirmar que o ganho de energia liquida do pranchamento
otimo face a volta de referencia e maior a sol baixo do que a sol alto, a
assinatura fisica central da Fase tres: a sol alto o painel ja esta bem
orientado e pranchar so custa arrasto.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openmdao.api as om
import pytest

from src.io import params
from src.phases import phase3_loiter_3d as p3
from src.physics import solar
from src.run import build_driver

# A Fase tres usa o pyOptSparseDriver com IPOPT por omissao, ver a nota
# da orbita de forma livre no README: a orbita e muito nao
# linear e o SLSQP nao converge, por isso nao
# ha um caminho de fallback util para estes testes. O pyOptSparse com IPOPT
# so esta disponivel por conda-forge, ver a seccao de driver opcional do
# README, e nem sempre esta instalado. Sem ele, salta-se o modulo inteiro
# com uma razao explicita, em vez de deixar 9 erros e 2 falhas de import.
pytest.importorskip(
    "pyoptsparse",
    reason=(
        "Fase 3 requer o pyOptSparseDriver com IPOPT (opcional, so por conda-forge); "
        "ver a seccao de driver opcional do README"
    ),
)

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_TEST_PATH = ROOT / "tests" / "fixtures" / "aircraft_test.yaml"
SCENARIO_TEST_PATH = ROOT / "tests" / "fixtures" / "scenario_test.yaml"

LOW_SUN_ELEVATION_DEG = 20.0
HIGH_SUN_ELEVATION_DEG = 60.0


def _build_driver():
    """Driver de teste da Fase tres: pyOptSparseDriver com IPOPT, mesma configuracao de src/run.py.

    acceptable_tol e acceptable_iter deixam o IPOPT aceitar um ponto
    pratico assim que a violacao de restricao fica pequena e estavel, em
    vez de insistir em polir ate ao ruido numerico junto ao limite da
    zona de vigilancia, ver a nota de cabecalho de src/run.py.
    """
    driver = build_driver("pyoptsparse", "IPOPT")
    driver.opt_settings["tol"] = 1e-6
    driver.opt_settings["max_iter"] = 4000
    driver.opt_settings["print_level"] = 0
    driver.opt_settings["hessian_approximation"] = "limited-memory"
    driver.opt_settings["acceptable_tol"] = 1e-4
    driver.opt_settings["acceptable_iter"] = 5
    return driver


def _ipopt_converged(prob) -> bool:
    """Verifica o codigo de saida bruto do IPOPT, 0 ou 1, resolvido ou resolvido a nivel aceitavel.

    Mesmo espirito da verificacao do estado bruto do SciPy nas Fases dois
    e tres, nao confiar so na flag de sucesso do
    OpenMDAO.
    """
    return prob.driver.pyopt_solution.optInform["value"] in (0, 1)


def _solar_time_for_elevation(scenario_params: dict, elevation_deg: float) -> float:
    sc = p3._scenario_constants(scenario_params)
    day_of_year = solar.day_of_year_from_date(sc["date"])
    return solar.time_for_target_elevation(
        day_of_year, np.radians(sc["latitude"]), np.radians(elevation_deg), morning=True
    )


def _solve_phase3(aircraft_params, scenario_params, t_solar_hours, num_segments=10):
    prob, phase, reference = p3.build_phase3_problem(
        aircraft_params,
        scenario_params,
        aircraft_name="AeronaveTeste",
        t_solar_hours=t_solar_hours,
        num_segments=num_segments,
        transcription_order=3,
    )
    prob.driver = _build_driver()
    prob.setup()
    p3.set_initial_guess(prob, phase, scenario_params, t_solar_hours, reference)
    result = prob.run_driver()
    return prob, result, reference


@pytest.fixture(scope="module")
def aircraft_and_scenario():
    aircraft_params = params.load_aircraft_params(AIRCRAFT_TEST_PATH)
    scenario_params = params.load_scenario_params(SCENARIO_TEST_PATH)
    return aircraft_params, scenario_params


@pytest.fixture(scope="module")
def solved_low_sun(aircraft_and_scenario):
    aircraft_params, scenario_params = aircraft_and_scenario
    t_sun = _solar_time_for_elevation(scenario_params, LOW_SUN_ELEVATION_DEG)
    prob, result, reference = _solve_phase3(aircraft_params, scenario_params, t_sun)
    return prob, result, reference


@pytest.fixture(scope="module")
def solved_high_sun(aircraft_and_scenario):
    aircraft_params, scenario_params = aircraft_and_scenario
    t_sun = _solar_time_for_elevation(scenario_params, HIGH_SUN_ELEVATION_DEG)
    prob, result, reference = _solve_phase3(aircraft_params, scenario_params, t_sun)
    return prob, result, reference


def test_phase3_converges_low_sun(solved_low_sun):
    prob, result, _ = solved_low_sun
    assert result.success
    assert _ipopt_converged(prob)


def test_phase3_converges_high_sun(solved_high_sun):
    prob, result, _ = solved_high_sun
    assert result.success
    assert _ipopt_converged(prob)


def test_phase3_orbit_closes(solved_low_sun):
    """x, y regressam ao ponto de partida, livre, nao fixo, e psi varre exatamente uma volta completa.

    O ponto de partida em x e y ja nao fica fixo na origem, ver a nota de
    cabecalho de src/phases/phase3_loiter_3d.py sobre a zona de
    vigilancia centrada na origem, nao no ponto de partida: o fecho e
    x final igual a x inicial, y final igual a y inicial, ligacao de
    periodicidade, nao um valor numerico fixo.
    """
    prob, _, _ = solved_low_sun
    phase_path = "traj.loiter3d"
    x = prob.get_val(f"{phase_path}.timeseries.x", units="m").flatten()
    y = prob.get_val(f"{phase_path}.timeseries.y", units="m").flatten()
    psi = prob.get_val(f"{phase_path}.timeseries.psi", units="rad").flatten()

    assert x[-1] == pytest.approx(x[0], abs=1e-2)
    assert y[-1] == pytest.approx(y[0], abs=1e-2)
    assert psi[0] == pytest.approx(0.0, abs=1e-9)
    assert psi[-1] == pytest.approx(2.0 * np.pi, abs=1e-6)


def test_phase3_respects_zone_and_box_limits(solved_low_sun, aircraft_and_scenario):
    """A orbita fica dentro da zona de vigilancia e respeita os limites de caixa, phi ate phi_max."""
    prob, _, _ = solved_low_sun
    aircraft_params, scenario_params = aircraft_and_scenario
    phase_path = "traj.loiter3d"

    v = prob.get_val(f"{phase_path}.timeseries.v", units="m/s").flatten()
    phi = prob.get_val(f"{phase_path}.timeseries.phi", units="rad").flatten()
    CL = prob.get_val(f"{phase_path}.timeseries.CL").flatten()
    radius_sq = prob.get_val(f"{phase_path}.timeseries.radius_sq", units="m**2").flatten()

    v_min, _ = params.require_value(aircraft_params, "flight_envelope.v_min")
    v_max, _ = params.require_value(aircraft_params, "flight_envelope.v_max")
    cl_min, _ = params.require_value(aircraft_params, "aerodynamics.cl_min")
    cl_max, _ = params.require_value(aircraft_params, "aerodynamics.cl_max")
    ac = p3._aircraft_constants(aircraft_params, aircraft_name="AeronaveTeste")
    phi_max = p3._bank_angle_max(ac)
    sc = p3._scenario_constants(scenario_params)

    assert np.all(v >= v_min - 1e-6) and np.all(v <= v_max + 1e-6)
    assert np.all(phi >= -1e-6) and np.all(phi <= phi_max + 1e-6)
    assert np.all(CL >= cl_min - 1e-6) and np.all(CL <= cl_max + 1e-6)
    # Folga relativa, a restricao de trajeto de zona e imposta em unidades
    # de m**2, com tolerancia numerica do IPOPT junto ao limite.
    assert np.all(radius_sq <= sc["radius_r_loiter"] ** 2 * (1.0 + 1e-4))


def test_phase3_bank_gain_larger_at_low_sun_than_high_sun(solved_low_sun, solved_high_sun):
    """A assinatura fisica central da Fase tres: o ganho do pranchamento e maior a sol baixo.

    A sol alto o painel ja esta bem orientado, quase perpendicular ao
    feixe mesmo sem pranchar, e pranchar so acrescenta arrasto, por isso
    o ganho fica proximo de zero ou negativo; a sol baixo o ganho e
    claramente positivo e maior, ver a nota de cabecalho de
    src/phases/phase3_loiter_3d.py.
    """
    prob_low, _, reference_low = solved_low_sun
    prob_high, _, reference_high = solved_high_sun

    gain_low = p3.bank_gain_j(prob_low, reference_low)
    gain_high = p3.bank_gain_j(prob_high, reference_high)

    assert gain_low > gain_high
    assert gain_low > 0.0


def test_reference_loiter_bank_angle_positive_and_small(solved_low_sun):
    """O pranchamento de referencia e pequeno mas nao nulo, a volta equivalente a Fase dois."""
    _, _, reference = solved_low_sun
    assert 0.0 < reference["phi_rad"] < np.radians(20.0)


def test_reference_speed_within_loiter_speed_for_zone_admissibility(solved_low_sun, aircraft_and_scenario):
    """A velocidade de referencia nunca excede loiter.speed_v_loiter.

    O raio geometrico da volta de referencia, um circulo verdadeiro
    porque phi e v sao constantes, e v * radius_r_loiter / speed_v_loiter,
    ver a nota de cabecalho de reference_loiter_result: acima de
    speed_v_loiter esse raio excederia o raio da propria zona de
    vigilancia, uma referencia geometricamente inadmissivel para o
    problema de otimizacao que se quer comparar.
    """
    _, _, reference = solved_low_sun
    _, scenario_params = aircraft_and_scenario
    sc = p3._scenario_constants(scenario_params)
    assert reference["v"] <= sc["speed_v_loiter"] + 1e-9


def test_reference_net_energy_computed_on_same_mesh_as_optimized(solved_low_sun):
    """A energia liquida da referencia usada na comparacao vem da mesma malha da orbita otimizada.

    reference guarda tambem net_energy_j_analytic, o valor da integracao
    trapezoidal fina usado so para escolher phi_ref e v_ref, ver
    reference_loiter_result; o valor usado na comparacao do ganho,
    net_energy_j, vem de solve_reference_on_mesh, calculado na mesma
    malha da orbita otimizada, e deve ficar proximo do analitico, a mesma
    volta fisica, so discretizada de forma diferente.
    """
    _, _, reference = solved_low_sun
    assert "net_energy_j_analytic" in reference
    assert reference["net_energy_j"] != reference["net_energy_j_analytic"]
    relative_diff = abs(reference["net_energy_j"] - reference["net_energy_j_analytic"]) / abs(
        reference["net_energy_j_analytic"]
    )
    assert relative_diff < 0.05


def test_phase3_optimized_never_worse_than_reference(solved_low_sun, solved_high_sun):
    """Verificacao de sanidade: a energia otimizada nunca fica abaixo da referencia.

    A volta de referencia, resolvida na mesma malha por
    solve_reference_on_mesh, e um ponto admissivel do problema de
    otimizacao completo, ver a nota de cabecalho do modulo; a energia
    otimizada nunca deveria ficar abaixo dela para alem de uma tolerancia
    pequena.
    assert_optimized_not_worse_than_reference nao deve levantar excecao nenhuma, e bank_gain_j, que a chama por
    dentro, ja e exercitado pelos outros testes desta fase sem levantar.
    """
    for prob, _, reference in (solved_low_sun, solved_high_sun):
        p3.assert_optimized_not_worse_than_reference(prob, reference)
        optimized = p3.optimized_net_energy_j(prob)
        tolerance_j = max(abs(reference["net_energy_j"]), 1.0) * 1e-3
        assert optimized >= reference["net_energy_j"] - tolerance_j


def test_phase3_mesh_convergence_reports_gain_per_mesh(aircraft_and_scenario):
    """A convergencia de malha da Fase tres corre a varios num_segments e reporta o ganho a cada uma.

    Usa duas malhas modestas, 10 e 14, em vez do trio 10, 16, 24 do
    resumo.json de src/run.py, para manter o tempo deste teste razoavel:
    o objetivo aqui e validar o mecanismo de convergencia de malha, com
    refinamento sucessivo se uma malha nao produzir um ganho fiavel a
    partir da estimativa habitual, e o formato da tabela devolvida, nao
    reproduzir o resumo completo. gain_j so fica preenchido quando o
    driver convergiu E a verificacao de sanidade passou,
    ver _run_phase3_optimization: um driver que reporta sucesso mas
    converge para um otimo local pior do que a referencia tambem fica
    com gain_j None, por isso o teste nao
    assume que "success" implica gain_j preenchido, so que sempre que
    gain_j existe respeita a tolerancia de sanidade.
    """
    from src.run import _run_phase3_mesh_convergence

    aircraft_params, scenario_params = aircraft_and_scenario

    class _Args:
        driver = "pyoptsparse"
        optimizer = "IPOPT"
        transcription_order = 3

    mesh_rows = _run_phase3_mesh_convergence(
        p3,
        aircraft_params,
        scenario_params,
        "AeronaveTeste",
        _Args(),
        LOW_SUN_ELEVATION_DEG,
        mesh_sizes=(10, 14),
    )

    assert len(mesh_rows) == 2
    assert [row["num_segments"] for row in mesh_rows] == [10, 14]
    for row in mesh_rows:
        if row["gain_j"] is not None:
            tolerance_j = max(abs(row["reference"]["net_energy_j"]), 1.0) * 1e-3
            assert row["gain_j"] >= -tolerance_j


def test_phase3_converges_in_summer_condition_real_aircraft():
    """A Fase tres converge, IPOPT resolvido ou resolvido a nivel aceitavel, com aeronave e cenario reais.

    AtlantikSolar e o cenario loiter_verao, mesma escolha de plataforma
    da Fase dois, ver a nota de cabecalho de tests/test_phase2.py: a
    bateria pequena do LEEUAV nao e relevante aqui, a Fase tres nao tem
    restricao de reserva ativa numa unica volta curta, mas mantem-se a
    mesma plataforma de referencia primaria do estudo por consistencia.
    """
    aircraft_params = params.load_aircraft_params(ROOT / "config" / "aircraft" / "atlantiksolar.yaml")
    scenario_params = params.load_scenario_params(ROOT / "config" / "scenario" / "loiter_verao.yaml")

    t_sun = _solar_time_for_elevation(scenario_params, LOW_SUN_ELEVATION_DEG)
    prob, phase, reference = p3.build_phase3_problem(
        aircraft_params,
        scenario_params,
        aircraft_name="AtlantikSolar",
        t_solar_hours=t_sun,
        num_segments=10,
        transcription_order=3,
    )
    prob.driver = _build_driver()
    prob.setup()
    p3.set_initial_guess(prob, phase, scenario_params, t_sun, reference)
    result = prob.run_driver()

    assert result.success
    assert _ipopt_converged(prob)

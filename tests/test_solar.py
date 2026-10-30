"""Testes do modelo solar, contra valores de referencia da tese da Parada, cap. 5.

Valida primeiro a geometria solar, declinacao e altitude, depois a
irradiancia de ceu limpo e por fim o componente OpenMDAO completo,
incluindo as derivadas por complex step. Esta validacao geometrica e o
primeiro degrau da disciplina pedida, antes de a Fase zero poder
confiar no modelo solar para reproduzir uma autonomia publicada.
"""
from __future__ import annotations

import numpy as np
import openmdao.api as om
import pytest

from src.physics import solar


LATITUDE_DEG = 40.33  # Regiao da Serra da Estrela, mesma dos cenarios ilustrativos
JUNE_SOLSTICE_DAY = 172
DECEMBER_SOLSTICE_DAY = 355
MARCH_EQUINOX_DAY = 80
SEPTEMBER_EQUINOX_DAY = 266


def test_declination_june_solstice():
    delta_deg = np.degrees(solar.solar_declination(JUNE_SOLSTICE_DAY))
    assert delta_deg == pytest.approx(23.44, abs=0.05)


def test_declination_december_solstice():
    delta_deg = np.degrees(solar.solar_declination(DECEMBER_SOLSTICE_DAY))
    assert delta_deg == pytest.approx(-23.44, abs=0.05)


def test_declination_equinoxes_near_zero():
    delta_march_deg = np.degrees(solar.solar_declination(MARCH_EQUINOX_DAY))
    delta_september_deg = np.degrees(solar.solar_declination(SEPTEMBER_EQUINOX_DAY))
    assert delta_march_deg == pytest.approx(0.0, abs=0.5)
    assert delta_september_deg == pytest.approx(0.0, abs=0.5)


def test_solar_noon_altitude_at_equinox_equals_ninety_minus_latitude():
    psi_rad = np.radians(LATITUDE_DEG)
    delta = solar.solar_declination(MARCH_EQUINOX_DAY)
    sin_h0 = solar.solar_elevation_sin(12.0, psi_rad, delta)
    h0_deg = np.degrees(np.arcsin(sin_h0))
    assert h0_deg == pytest.approx(90.0 - LATITUDE_DEG, abs=0.5)


def test_clear_sky_global_irradiance_summer_noon_is_physically_plausible():
    psi_rad = np.radians(LATITUDE_DEG)
    ghc = solar.clear_sky_global_horizontal(
        JUNE_SOLSTICE_DAY, t_hours=12.0, latitude_rad=psi_rad, altitude_m=0.0, linke_turbidity=3.0
    )
    assert 850.0 <= float(ghc) <= 1100.0


def test_clear_sky_global_irradiance_is_zero_at_night():
    psi_rad = np.radians(LATITUDE_DEG)
    ghc_midnight = solar.clear_sky_global_horizontal(
        JUNE_SOLSTICE_DAY, t_hours=0.0, latitude_rad=psi_rad, altitude_m=0.0, linke_turbidity=3.0
    )
    assert float(ghc_midnight) == pytest.approx(0.0, abs=1e-9)


# Local e condicao de referencia da Parada, usados nos novos alvos de validacao da
# Fase zero, ver a nota de cabecalho de src/phases/phase0_reproduce.py e o cenario
# config/scenario/validacao_parada.yaml, que usa exatamente esta condicao.
PAMPILHOSA_LATITUDE_DEG = 40.05
PAMPILHOSA_ALTITUDE_M = 1300.0
REFERENCE_LINKE_TURBIDITY = 3.0

PEAK_IRRADIANCE_MARCH_REFERENCE_W_M2 = 853.0
DAILY_IRRADIATION_MARCH_REFERENCE_KWH_M2 = 6.16
PEAK_IRRADIANCE_AUGUST_REFERENCE_W_M2 = 990.0
DAILY_IRRADIATION_AUGUST_REFERENCE_KWH_M2 = 8.0


def test_march_equinox_peak_irradiance_matches_reference_within_five_percent():
    psi_rad = np.radians(PAMPILHOSA_LATITUDE_DEG)
    peak = solar.clear_sky_global_horizontal(
        MARCH_EQUINOX_DAY, t_hours=12.0, latitude_rad=psi_rad, altitude_m=PAMPILHOSA_ALTITUDE_M,
        linke_turbidity=REFERENCE_LINKE_TURBIDITY,
    )
    assert float(peak) == pytest.approx(PEAK_IRRADIANCE_MARCH_REFERENCE_W_M2, rel=0.05)


def test_march_equinox_daily_irradiation_matches_reference_within_five_percent():
    psi_rad = np.radians(PAMPILHOSA_LATITUDE_DEG)
    daily_j_m2 = solar.daily_irradiation_horizontal(
        MARCH_EQUINOX_DAY, psi_rad, PAMPILHOSA_ALTITUDE_M, REFERENCE_LINKE_TURBIDITY
    )
    daily_kwh_m2 = daily_j_m2 / 3.6e6
    assert daily_kwh_m2 == pytest.approx(DAILY_IRRADIATION_MARCH_REFERENCE_KWH_M2, rel=0.05)


def test_august_peak_irradiance_same_order_of_magnitude_as_reference():
    """Verificacao adicional em agosto, ordem de grandeza, nao a tolerancia estrita de marco.

    A tese da Parada nao da um dia exato de agosto, so a ordem de
    grandeza, por isso este teste usa uma margem mais larga do que o
    teste de marco, que tem um dia de referencia exato, o equinocio.
    """
    psi_rad = np.radians(PAMPILHOSA_LATITUDE_DEG)
    august_day = solar.day_of_year_from_date("2026-08-15")
    peak = solar.clear_sky_global_horizontal(
        august_day, t_hours=12.0, latitude_rad=psi_rad, altitude_m=PAMPILHOSA_ALTITUDE_M,
        linke_turbidity=REFERENCE_LINKE_TURBIDITY,
    )
    assert float(peak) == pytest.approx(PEAK_IRRADIANCE_AUGUST_REFERENCE_W_M2, rel=0.1)


def test_august_daily_irradiation_same_order_of_magnitude_as_reference():
    psi_rad = np.radians(PAMPILHOSA_LATITUDE_DEG)
    august_day = solar.day_of_year_from_date("2026-08-15")
    daily_j_m2 = solar.daily_irradiation_horizontal(
        august_day, psi_rad, PAMPILHOSA_ALTITUDE_M, REFERENCE_LINKE_TURBIDITY
    )
    daily_kwh_m2 = daily_j_m2 / 3.6e6
    assert daily_kwh_m2 == pytest.approx(DAILY_IRRADIATION_AUGUST_REFERENCE_KWH_M2, rel=0.1)


def _build_solar_problem(num_nodes=5, **overrides):
    options = dict(
        num_nodes=num_nodes,
        day_of_year=JUNE_SOLSTICE_DAY,
        latitude=LATITUDE_DEG,
        linke_turbidity=3.0,
        clearness_index=1.0,
        panel_area=0.80,
        harvest_efficiency=0.165,
    )
    options.update(overrides)
    prob = om.Problem()
    prob.model.add_subsystem("solar", solar.SolarPowerComp(**options), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_solar_power_positive_at_noon_and_zero_at_night():
    prob = _build_solar_problem(num_nodes=2)
    prob.set_val("t", [0.0, 12.0], units="h")
    prob.set_val("h", [1000.0, 1000.0], units="m")
    prob.run_model()

    P = prob.get_val("P_solar", units="W")
    assert P[0] == pytest.approx(0.0, abs=1e-9)
    assert P[1] > 0.0


def test_solar_power_scales_with_harvest_efficiency_and_area():
    prob_a = _build_solar_problem(num_nodes=1, panel_area=1.0, harvest_efficiency=0.1)
    prob_a.set_val("t", [12.0], units="h")
    prob_a.set_val("h", [1000.0], units="m")
    prob_a.run_model()

    prob_b = _build_solar_problem(num_nodes=1, panel_area=2.0, harvest_efficiency=0.1)
    prob_b.set_val("t", [12.0], units="h")
    prob_b.set_val("h", [1000.0], units="m")
    prob_b.run_model()

    P_a = prob_a.get_val("P_solar", units="W")[0]
    P_b = prob_b.get_val("P_solar", units="W")[0]
    assert P_b == pytest.approx(2.0 * P_a, rel=1e-6)


def test_clearness_index_derates_power_linearly():
    prob_clear = _build_solar_problem(num_nodes=1, clearness_index=1.0)
    prob_clear.set_val("t", [12.0], units="h")
    prob_clear.set_val("h", [1000.0], units="m")
    prob_clear.run_model()

    prob_real = _build_solar_problem(num_nodes=1, clearness_index=0.6)
    prob_real.set_val("t", [12.0], units="h")
    prob_real.set_val("h", [1000.0], units="m")
    prob_real.run_model()

    P_clear = prob_clear.get_val("P_solar", units="W")[0]
    P_real = prob_real.get_val("P_solar", units="W")[0]
    assert P_real == pytest.approx(0.6 * P_clear, rel=1e-6)


def test_solar_partials_match_complex_step():
    prob = _build_solar_problem(num_nodes=4)
    rng = np.random.default_rng(2)
    prob.set_val("t", rng.uniform(5.0, 19.0, size=4), units="h")
    prob.set_val("h", rng.uniform(100.0, 2000.0, size=4), units="m")
    prob.run_model()

    # As derivadas do componente ja sao calculadas por complex step, ver a
    # nota em SolarPowerComp. A verificacao aqui usa diferencas finitas
    # como metodo independente, para confirmar que o compute() esta
    # corretamente escrito e que a cadeia de calculo e, de facto,
    # segura sob perturbacao complexa.
    data = prob.check_partials(method="fd", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            np.testing.assert_allclose(pair_data["J_fwd"], pair_data["J_fd"], atol=1e-4, rtol=1e-3)


def test_day_of_year_from_date():
    assert solar.day_of_year_from_date("2026-01-01") == 1
    assert solar.day_of_year_from_date("2026-03-21") == 80


def test_sunrise_time_at_equinox_is_six_hours():
    # No equinocio, dia e noite tem a mesma duracao em qualquer latitude,
    # por isso o nascer do sol, em hora solar local, e sempre as 6h.
    psi_rad = np.radians(LATITUDE_DEG)
    t_sunrise = solar.sunrise_time_hours(MARCH_EQUINOX_DAY, psi_rad)
    assert t_sunrise == pytest.approx(6.0, abs=0.1)


def test_sunrise_time_earlier_in_summer_than_at_equinox():
    psi_rad = np.radians(LATITUDE_DEG)
    t_sunrise_equinox = solar.sunrise_time_hours(MARCH_EQUINOX_DAY, psi_rad)
    t_sunrise_summer = solar.sunrise_time_hours(JUNE_SOLSTICE_DAY, psi_rad)
    assert t_sunrise_summer < t_sunrise_equinox


# Testes do vetor do sol e do azimute da Fase tres, ver a nota de
# cabecalho de src/physics/solar.py.


def test_sun_vector_is_unit_length():
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(JUNE_SOLSTICE_DAY)
    rng = np.random.default_rng(3)
    t_hours = rng.uniform(0.0, 24.0, size=20)
    sun_vector = solar.sun_vector_earth_frame(t_hours, psi_rad, declination)
    norm = np.sum(sun_vector**2, axis=-1)
    np.testing.assert_allclose(norm, 1.0, atol=1e-9)


def test_sun_vector_vertical_component_equals_elevation_sine():
    """A componente cima do vetor do sol e sempre sin(h0), a mesma grandeza ja validada."""
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(JUNE_SOLSTICE_DAY)
    t_hours = np.array([6.0, 9.0, 12.0, 15.0, 18.0])
    sin_h0_expected = solar.solar_elevation_sin(t_hours, psi_rad, declination)
    sun_vector = solar.sun_vector_earth_frame(t_hours, psi_rad, declination)
    np.testing.assert_allclose(sun_vector[..., 2], sin_h0_expected, atol=1e-12)


def test_solar_azimuth_faces_south_at_noon_in_northern_hemisphere():
    """Ao meio-dia solar, com a latitude maior do que a declinacao, o sol esta a Sul, azimute 180 graus."""
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(MARCH_EQUINOX_DAY)
    azimuth_deg = np.degrees(solar.solar_azimuth(12.0, psi_rad, declination))
    assert azimuth_deg == pytest.approx(180.0, abs=0.5)


def test_solar_azimuth_morning_is_east_of_south_afternoon_is_west_of_south():
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(MARCH_EQUINOX_DAY)
    azimuth_morning_deg = np.degrees(solar.solar_azimuth(8.0, psi_rad, declination))
    azimuth_afternoon_deg = np.degrees(solar.solar_azimuth(16.0, psi_rad, declination))
    # Convencao de bussola, Norte a zero, Este a 90: manha entre Este e Sul,
    # tarde entre Sul e Oeste.
    assert 90.0 < azimuth_morning_deg < 180.0
    assert 180.0 < azimuth_afternoon_deg < 270.0


def test_time_for_target_elevation_matches_sunrise_at_zero():
    """Alvo de elevacao zero e exatamente o nascer do sol, ja validado em sunrise_time_hours."""
    psi_rad = np.radians(LATITUDE_DEG)
    t_sunrise = solar.sunrise_time_hours(MARCH_EQUINOX_DAY, psi_rad)
    t_target = solar.time_for_target_elevation(MARCH_EQUINOX_DAY, psi_rad, 0.0, morning=True)
    assert t_target == pytest.approx(t_sunrise, abs=1e-6)


def test_time_for_target_elevation_round_trips_through_elevation_sine():
    """A hora encontrada, usada de volta na formula de elevacao, reproduz o alvo pedido."""
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(JUNE_SOLSTICE_DAY)
    target_elevation_rad = np.radians(20.0)
    t_morning = solar.time_for_target_elevation(JUNE_SOLSTICE_DAY, psi_rad, target_elevation_rad, morning=True)
    sin_h0 = solar.solar_elevation_sin(t_morning, psi_rad, declination)
    assert float(np.arcsin(sin_h0)) == pytest.approx(target_elevation_rad, abs=1e-6)
    assert t_morning < 12.0

    t_afternoon = solar.time_for_target_elevation(JUNE_SOLSTICE_DAY, psi_rad, target_elevation_rad, morning=False)
    sin_h0_afternoon = solar.solar_elevation_sin(t_afternoon, psi_rad, declination)
    assert float(np.arcsin(sin_h0_afternoon)) == pytest.approx(target_elevation_rad, abs=1e-6)
    assert t_afternoon > 12.0


# Testes da normal do painel e da potencia de feixe inclinada da
# Fase tres.


def test_panel_normal_vertical_at_zero_bank():
    """A phi igual a zero a normal do painel e vertical, o caso horizontal das Fases zero e dois."""
    psi_values = np.array([0.0, 1.0, 3.5, -2.0])
    normal = solar.panel_normal_vector(0.0, psi_values)
    expected = np.zeros((4, 3))
    expected[:, 2] = 1.0
    np.testing.assert_allclose(normal, expected, atol=1e-12)


def test_panel_normal_is_unit_length():
    rng = np.random.default_rng(4)
    phi = rng.uniform(-1.0, 1.0, size=15)
    psi = rng.uniform(0.0, 2.0 * np.pi, size=15)
    normal = solar.panel_normal_vector(phi, psi)
    norm = np.sum(normal**2, axis=-1)
    np.testing.assert_allclose(norm, 1.0, atol=1e-12)


def test_panel_normal_average_dot_sun_over_full_turn_equals_cosine_phi_times_elevation_sine():
    """Media do produto escalar ao longo de uma volta completa de rumo, phi constante, da cos(phi) sin(h0).

    Verifica a concavidade do cosseno da Fase tres:
    o produto escalar nao clipado, antes do maximo com zero, tem media
    exatamente cos(phi) sin(h0) ao longo de uma volta completa de rumo,
    porque as componentes leste e norte da normal, proporcionais a
    sin(psi) e cos(psi), tem media nula. E menor do que sin(h0), pior do
    que o painel horizontal, porque cos(phi) <= 1.
    """
    psi_rad = np.radians(LATITUDE_DEG)
    declination = solar.solar_declination(JUNE_SOLSTICE_DAY)
    t_fixed = 10.0
    sin_h0 = float(solar.solar_elevation_sin(t_fixed, psi_rad, declination))
    sun_vector = solar.sun_vector_earth_frame(t_fixed, psi_rad, declination)

    psi_sweep = np.linspace(0.0, 2.0 * np.pi, 2001)
    for phi in (0.0, np.radians(10.0), np.radians(30.0)):
        normal = solar.panel_normal_vector(phi, psi_sweep)
        dot = np.sum(normal * sun_vector, axis=-1)
        mean_dot = float(np.trapezoid(dot, psi_sweep) / (2.0 * np.pi))
        assert mean_dot == pytest.approx(np.cos(phi) * sin_h0, abs=1e-3)


def test_clear_sky_diffuse_tilted_reduces_to_horizontal_when_cos_tilt_is_one():
    diffuse_horizontal = 123.4
    assert solar.clear_sky_diffuse_tilted(diffuse_horizontal, 1.0) == pytest.approx(diffuse_horizontal)


def test_clear_sky_diffuse_tilted_halves_when_panel_is_vertical():
    """cos(tilt) igual a zero, painel na vertical, ve so metade do ceu, fator de vista um meio."""
    diffuse_horizontal = 100.0
    assert solar.clear_sky_diffuse_tilted(diffuse_horizontal, 0.0) == pytest.approx(50.0)


def test_solar_power_with_banked_panel_matches_manual_projection():
    """SolarPowerComp com panel_normal inclinado reproduz o calculo manual da potencia de feixe e difusa."""
    prob = _build_solar_problem(num_nodes=1)
    phi = np.radians(25.0)
    psi = np.radians(60.0)
    normal = solar.panel_normal_vector(phi, psi)
    prob.set_val("t", [10.0], units="h")
    prob.set_val("h", [1000.0], units="m")
    prob.set_val("panel_normal", normal.reshape(1, 3))
    prob.run_model()

    declination = solar.solar_declination(JUNE_SOLSTICE_DAY)
    sin_h0 = solar.solar_elevation_sin(10.0, np.radians(LATITUDE_DEG), declination)
    B0c = solar.clear_sky_beam_normal(JUNE_SOLSTICE_DAY, sin_h0, 1000.0, 3.0)
    Dhc = solar.clear_sky_diffuse_horizontal(JUNE_SOLSTICE_DAY, sin_h0, 3.0)
    sun_vector = solar.sun_vector_earth_frame(10.0, np.radians(LATITUDE_DEG), declination)
    cos_incidence = max(0.0, float(np.dot(sun_vector, normal)))
    Dtc = solar.clear_sky_diffuse_tilted(Dhc, normal[2])
    G_expected = B0c * cos_incidence + Dtc

    assert prob.get_val("solar_irradiance", units="W/m**2")[0] == pytest.approx(float(G_expected), rel=1e-9)


def test_solar_partials_match_complex_step_with_banked_panel():
    """As mesmas derivadas por complex step, mas com panel_normal inclinado, nao so o vertical por omissao."""
    prob = _build_solar_problem(num_nodes=4)
    rng = np.random.default_rng(5)
    prob.set_val("t", rng.uniform(5.0, 19.0, size=4), units="h")
    prob.set_val("h", rng.uniform(100.0, 2000.0, size=4), units="m")
    phi = rng.uniform(-0.5, 0.5, size=4)
    psi = rng.uniform(0.0, 2.0 * np.pi, size=4)
    prob.set_val("panel_normal", solar.panel_normal_vector(phi, psi))
    prob.run_model()

    data = prob.check_partials(method="fd", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            np.testing.assert_allclose(pair_data["J_fwd"], pair_data["J_fd"], atol=1e-4, rtol=1e-3)


def _build_panel_normal_problem(num_nodes=4):
    prob = om.Problem()
    prob.model.add_subsystem("panel_normal", solar.PanelNormalComp(num_nodes=num_nodes), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    return prob


def test_panel_normal_comp_matches_pure_function():
    prob = _build_panel_normal_problem(num_nodes=3)
    phi = np.array([0.0, 0.2, -0.35])
    psi = np.array([0.0, 1.5, 4.2])
    prob.set_val("phi", phi, units="rad")
    prob.set_val("psi", psi, units="rad")
    prob.run_model()

    expected = solar.panel_normal_vector(phi, psi)
    np.testing.assert_allclose(prob.get_val("panel_normal"), expected, atol=1e-12)


def test_panel_normal_comp_partials_match_complex_step():
    prob = _build_panel_normal_problem(num_nodes=4)
    rng = np.random.default_rng(6)
    prob.set_val("phi", rng.uniform(-0.6, 0.6, size=4), units="rad")
    prob.set_val("psi", rng.uniform(0.0, 2.0 * np.pi, size=4), units="rad")
    prob.run_model()

    data = prob.check_partials(method="cs", out_stream=None)
    for comp_data in data.values():
        for pair_data in comp_data.values():
            jac_fwd = pair_data.get("J_fwd", np.zeros_like(pair_data["J_fd"]))
            np.testing.assert_allclose(jac_fwd, pair_data["J_fd"], atol=1e-8, rtol=1e-6)

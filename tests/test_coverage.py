"""Testes do Bloco C, cobertura nacional ponderada por risco, ver src/sim/coverage.py.

Verifica a cadeia: campo de risco normalizado sobre Portugal continental,
raio de excursao derivado do orcamento de tempo de resposta do Bloco D,
cobertura gulosa de discos ponderada por risco, e sintese do numero de
drones. Os testes do campo de risco e da cobertura sao puramente
numericos, sobre grelhas pequenas. O unico teste que paga integracao de
trajetorias e o da inversao do T(r), com uma grelha de raios grossa.
"""
from pathlib import Path

import numpy as np
import pytest

from src.io import params
from src.sim import coverage

ROOT = Path(__file__).resolve().parent.parent
ATLANTIKSOLAR_PATH = ROOT / "config" / "aircraft" / "atlantiksolar.yaml"
EXCURSAO_BASE_PATH = ROOT / "config" / "scenario" / "excursao_base.yaml"
RISK_PATH = ROOT / "config" / "risco" / "portugal_parametrico.yaml"
RISK_ICNF_PATH = ROOT / "config" / "risco" / "portugal_icnf_areaardida.yaml"
RISCO_PONTOS_CSV = ROOT / "data" / "risco_pontos.csv"


# ---------------------------------------------------------------------------
# Geodesia e campo de risco.
# ---------------------------------------------------------------------------


def test_haversine_one_degree_latitude():
    """Um grau de latitude sao cerca de 111.2 km em qualquer longitude."""
    d = coverage._haversine_km(40.0, -8.0, 41.0, -8.0)
    assert d == pytest.approx(111.19, rel=1e-3)


def test_risk_field_normalized_and_peaks_at_hotspot():
    """O campo de risco parametrico fica no intervalo zero a um, com o maximo
    igual a um, e o risco junto a um foco e maior do que num canto afastado."""
    cfg = coverage.load_risk_config(RISK_PATH)
    grid = coverage.build_risk_grid(cfg, risk_config_path=RISK_PATH)

    risk = grid["risk"]
    assert risk.min() >= 0.0
    assert risk.max() == pytest.approx(1.0)

    hs = cfg["risk_field"]["hotspots"][0]
    d_to_hs = coverage._haversine_km(grid["lat"], grid["lon"], hs["lat"], hs["lon"])
    near = np.unravel_index(np.argmin(d_to_hs), d_to_hs.shape)
    corner = (0, 0)
    assert risk[near] > risk[corner]


def test_cell_area_decreases_with_latitude():
    """A area de celula da grelha, em km2, encolhe com o cosseno da latitude."""
    cfg = coverage.load_risk_config(RISK_PATH)
    grid = coverage.build_risk_grid(cfg, risk_config_path=RISK_PATH)
    area = grid["cell_area_km2"]
    assert area[0, 0] > area[-1, 0]


def test_pointfile_risk_field(tmp_path):
    """Um ficheiro de pontos lat,lon,weight produz um campo com o maximo perto do ponto dado."""
    csv_path = tmp_path / "pontos.csv"
    csv_path.write_text("lat,lon,weight\n40.0,-8.0,1.0\n", encoding="utf-8")

    cfg = coverage.load_risk_config(RISK_PATH)
    cfg["risk_field"] = {
        "type": "pointfile",
        "pointfile_path": str(csv_path),
        "pointfile_sigma_km": 20.0,
    }
    grid = coverage.build_risk_grid(cfg, risk_config_path=RISK_PATH)

    peak = np.unravel_index(np.argmax(grid["risk"]), grid["risk"].shape)
    assert grid["lat"][peak] == pytest.approx(40.0, abs=cfg["domain"]["grid_step_deg"])
    assert grid["lon"][peak] == pytest.approx(-8.0, abs=cfg["domain"]["grid_step_deg"])


def test_icnf_areaardida_config_valid():
    """O ficheiro de risco de dados reais valida, e do tipo pointfile, e cita a fonte ICNF.

    Nao depende do CSV: valida so a estrutura do YAML, que e o que o loader
    exige antes de ler o pointfile.
    """
    cfg = coverage.load_risk_config(RISK_ICNF_PATH)
    assert cfg["risk_field"]["type"] == "pointfile"
    assert cfg["risk_field"]["pointfile_path"].endswith("risco_pontos.csv")
    assert float(cfg["risk_field"]["pointfile_sigma_km"]) > 0.0
    assert "ICNF" in cfg["meta"]["source"]
    # bloco coverage completo, mesma validacao a mao que o parametrico
    coverage._validate_risk_config(cfg, str(RISK_ICNF_PATH))


@pytest.mark.skipif(
    not RISCO_PONTOS_CSV.exists(),
    reason="data/risco_pontos.csv nao gerado; correr python data/build_risco_pontos.py",
)
def test_icnf_areaardida_field_peaks_in_interior_centre():
    """Com o CSV real gerado, o campo de risco fica normalizado a [0, 1] e o
    maximo cai no interior centro, o Pinhal Interior e a Serra da Estrela,
    onde a area ardida historica do ICNF se concentra."""
    cfg = coverage.load_risk_config(RISK_ICNF_PATH)
    grid = coverage.build_risk_grid(cfg, risk_config_path=RISK_ICNF_PATH)

    risk = grid["risk"]
    assert risk.min() >= 0.0
    assert risk.max() == pytest.approx(1.0)

    peak = np.unravel_index(np.argmax(risk), risk.shape)
    assert 39.3 <= grid["lat"][peak] <= 41.6
    assert -8.7 <= grid["lon"][peak] <= -7.2


def test_validate_risk_config_rejects_missing_block():
    """Falta um bloco obrigatorio, a validacao tem de recusar com mensagem clara."""
    cfg = coverage.load_risk_config(RISK_PATH)
    del cfg["coverage"]
    with pytest.raises(params.ParameterError, match="coverage"):
        coverage._validate_risk_config(cfg, "teste")


# ---------------------------------------------------------------------------
# Cobertura gulosa de discos.
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_grid():
    """Grelha pequena com um unico foco central, para os testes de cobertura."""
    lats = np.arange(39.0, 41.01, 0.1)
    lons = np.arange(-9.0, -7.0 + 0.01, 0.1)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    dist = coverage._haversine_km(lat_grid, lon_grid, 40.0, -8.0)
    risk = np.exp(-0.5 * (dist / 40.0) ** 2)
    risk = risk / risk.max()
    dlat_km = 0.1 * coverage.KM_PER_DEG_LAT
    dlon_km = 0.1 * coverage.KM_PER_DEG_LAT * np.cos(np.radians(lat_grid))
    return {
        "lat": lat_grid,
        "lon": lon_grid,
        "risk": risk,
        "cell_area_km2": dlat_km * dlon_km,
        "lats": lats,
        "lons": lons,
    }


def _cover_cfg(**overrides):
    cfg = {
        "risk_threshold": 0.4,
        "covered_risk_target": 0.9,
        "candidate_grid_step_deg": 0.2,
        "drones_per_zone_on_station": 1,
        "drones_per_zone_reserve": 1,
        "expected_night_excursions_per_zone": 2,
    }
    cfg.update(overrides)
    return cfg


def test_greedy_cover_reaches_target_and_places_centres_in_risk(synthetic_grid):
    """A cobertura gulosa atinge a fracao alvo de risco e coloca todos os
    centros de zona em celulas com risco acima do limiar."""
    # alvo atingivel: a procura inclui as celulas abaixo do limiar
    cfg = _cover_cfg(covered_risk_target=0.6)
    result = coverage.greedy_weighted_cover(synthetic_grid, radius_m=25000.0, coverage_cfg=cfg)

    assert result["reached_target"]
    assert 0.0 <= result["covered_risk_fraction"] <= 1.0
    assert result["num_zones_m"] == len(result["centres"])
    assert result["num_zones_m"] >= 1

    lats, lons = synthetic_grid["lats"], synthetic_grid["lons"]
    for c in result["centres"]:
        i = int(np.clip(round((c["lat"] - lats[0]) / (lats[1] - lats[0])), 0, len(lats) - 1))
        j = int(np.clip(round((c["lon"] - lons[0]) / (lons[1] - lons[0])), 0, len(lons) - 1))
        assert synthetic_grid["risk"][i, j] >= cfg["risk_threshold"]


def test_larger_radius_never_needs_more_zones(synthetic_grid):
    """Um raio de cobertura maior nunca exige mais zonas do que um raio menor."""
    cfg = _cover_cfg()
    small = coverage.greedy_weighted_cover(synthetic_grid, radius_m=15000.0, coverage_cfg=cfg)
    large = coverage.greedy_weighted_cover(synthetic_grid, radius_m=40000.0, coverage_cfg=cfg)
    assert large["num_zones_m"] <= small["num_zones_m"]


# ---------------------------------------------------------------------------
# Sintese do numero de drones.
# ---------------------------------------------------------------------------


def test_fleet_size_is_zones_times_drones_per_zone():
    """Com capacidade por drone folgada, a estacao fica no baseline e N = M x (estacao + reserva)."""
    cover_result = {"num_zones_m": 12}
    cfg = _cover_cfg(drones_per_zone_on_station=1, drones_per_zone_reserve=2, expected_night_excursions_per_zone=2)
    fleet = coverage.synthesize_fleet(cover_result, cfg, night_excursion_capacity=3)
    assert fleet["drones_per_zone_on_station"] == 1  # ceil(2/3) = 1, nao sobe o baseline
    assert fleet["drones_per_zone"] == 3
    assert fleet["num_drones_n"] == 36
    assert not fleet["night_capacity_shortfall"]


def test_fleet_sizes_up_station_for_night_load_sharing():
    """Se cada drone so faz 1 excursao noturna e se esperam 2 por zona, a estacao sobe para 2,
    por partilha de carga, e a zona passa a cobrir a expectativa."""
    cover_result = {"num_zones_m": 5}
    cfg = _cover_cfg(drones_per_zone_on_station=1, drones_per_zone_reserve=1, expected_night_excursions_per_zone=2)
    fleet = coverage.synthesize_fleet(cover_result, cfg, night_excursion_capacity=1)
    assert fleet["drones_per_zone_on_station"] == 2
    assert fleet["zone_night_excursion_capacity"] == 2
    assert not fleet["night_operations_infeasible_at_r"]
    assert not fleet["night_capacity_shortfall"]
    assert fleet["num_drones_n"] == 5 * (2 + 1)


def test_fleet_flags_night_operations_infeasible_when_no_drone_crosses_night():
    """Capacidade por drone zero ao raio r: nenhum tamanho de frota sustenta operacao noturna."""
    cover_result = {"num_zones_m": 5}
    cfg = _cover_cfg(drones_per_zone_on_station=1, expected_night_excursions_per_zone=2)
    fleet = coverage.synthesize_fleet(cover_result, cfg, night_excursion_capacity=0)
    assert fleet["night_operations_infeasible_at_r"]
    assert fleet["night_capacity_shortfall"]
    assert fleet["drones_per_zone_on_station"] == 1  # fica no baseline, so cobertura de dia
    assert fleet["zone_night_excursion_capacity"] == 0


def test_fleet_station_never_below_operational_baseline():
    """Mesmo com capacidade por drone folgada, a estacao nunca desce abaixo do baseline operacional."""
    cover_result = {"num_zones_m": 3}
    cfg = _cover_cfg(drones_per_zone_on_station=2, expected_night_excursions_per_zone=2)
    fleet = coverage.synthesize_fleet(cover_result, cfg, night_excursion_capacity=10)
    assert fleet["drones_per_zone_on_station"] == 2


# ---------------------------------------------------------------------------
# Inversao do T(r) do Bloco D, com integracao de trajetorias.
# ---------------------------------------------------------------------------


def test_radius_from_response_budget_meets_target():
    """O raio derivado tem de dar um tempo de resposta perto do alvo e nao acima
    dele, e a curva T(r) tem de ser crescente."""
    aircraft_params = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    scenario_params = params.load_scenario_params(EXCURSAO_BASE_PATH)

    radii = np.linspace(2000.0, 40000.0, 6)
    result = coverage.radius_from_response_budget(
        aircraft_params, scenario_params, target_response_time_min=18.0, aircraft_name="AtlantikSolar", radii_m=radii
    )

    assert result["feasible"]
    assert result["response_time_at_r_s"] == pytest.approx(18.0 * 60.0, rel=0.05)
    t_curve = [p["response_time_s"] for p in result["curve"]]
    assert all(b > a for a, b in zip(t_curve, t_curve[1:]))


# ---------------------------------------------------------------------------
# Denominador da fracao coberta: toda a procura, nao so a acima do limiar.
# ---------------------------------------------------------------------------


def test_covered_fraction_counts_demand_below_threshold(synthetic_grid):
    result = coverage.greedy_weighted_cover(synthetic_grid, 25000.0, _cover_cfg())
    g = synthetic_grid
    covered = np.zeros(g["risk"].shape, dtype=bool)
    for c in result["centres"]:
        covered |= coverage._haversine_km(g["lat"], g["lon"], c["lat"], c["lon"]) <= 25.0
    weight = g["risk"] * g["cell_area_km2"]
    assert result["covered_risk_fraction"] == pytest.approx(weight[covered].sum() / weight.sum())


def test_pointfile_demand_is_raw_weight(tmp_path):
    csv_path = tmp_path / "pontos.csv"
    csv_path.write_text("lat,lon,weight\n40.0,-8.0,90.0\n38.0,-8.0,10.0\n", encoding="utf-8")
    cfg = coverage.load_risk_config(RISK_PATH)
    cfg["risk_field"] = {"type": "pointfile", "pointfile_path": str(csv_path)}
    grid = coverage.build_risk_grid(cfg, risk_config_path=RISK_PATH)
    result = coverage.greedy_weighted_cover(grid, 20000.0, _cover_cfg(covered_risk_target=0.85))
    assert result["num_zones_m"] == 1
    assert result["covered_risk_fraction"] == pytest.approx(0.9)


def test_unreachable_demand_not_reached(synthetic_grid):
    grid = dict(synthetic_grid)
    grid["demand"] = {
        "lat": np.array([40.0, 45.0]),
        "lon": np.array([-8.0, -8.0]),
        "weight": np.array([1.0, 1.0]),
    }
    result = coverage.greedy_weighted_cover(grid, 20000.0, _cover_cfg())
    assert not result["reached_target"]
    assert result["covered_risk_fraction"] == pytest.approx(0.5)

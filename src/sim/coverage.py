"""Bloco C do estudo de viabilidade: cobertura nacional ponderada por risco de incendio.

Ferramenta complementar, fora da escada de fidelidade, tal como
src/sim/battery_sizing.py, src/sim/excursion_forward.py e
src/sim/response_time.py: reutiliza a fisica ja existente no motor em vez
de a duplicar. Nao monta nenhum problema de otimizacao novo.

A frase de topo do estudo e "N drones em M zonas garantem resposta em
menos de T minutos, dado um raio de excursao r". O Bloco D ja da o T(r).
Este modulo cobre Portugal continental com M zonas de loiter, cada uma
uma estacao de drone que cobre um disco de raio r ponderado por risco de
incendio, e dai deriva o numero de drones N. A cadeia de raciocinio:

1. r a partir do orcamento de tempo de resposta. Dado um alvo
   target_response_time_min no ficheiro de risco, inverte-se o T(r) do
   Bloco D, src/sim/response_time.py, para o maior r com T(r) menor ou
   igual ao alvo, ver radius_from_response_budget. T(r) cresce de forma
   monotona com r, por isso a inversao e uma interpolacao simples da
   curva T contra r.

2. Campo de risco sobre Portugal continental. Uma grelha lat-lon do
   ficheiro de risco, ver build_risk_grid. Tipo parametric, um valor de
   fundo mais focos gaussianos; ou tipo pointfile, um CSV de colunas
   lat,lon,weight espalhado por um nucleo gaussiano. O campo e
   normalizado para o intervalo zero a um.

3. Colocacao de zonas. Cobertura gulosa de discos ponderada por risco,
   ver greedy_weighted_cover: coloca-se repetidamente o centro de zona
   candidato que cobre mais risco por cobrir dentro do raio r, ate a
   fracao de risco coberto atingir covered_risk_target ou nao haver mais
   ganho. So se colocam estacoes em celulas com risco acima do limiar,
   nao no mar nem em zonas de risco baixo.

4. Numero de drones. Por zona, drones em estacao mais reserva de
   manutencao e concorrencia, dois campos do ficheiro de risco. N total e
   M zonas vezes a soma dos dois. A capacidade de excursoes noturnas do
   Bloco D ao raio r derivado e comparada com
   expected_night_excursions_per_zone e o resumo assinala se ficar aquem.

O ficheiro de risco nao segue o esquema value / units / source dos
ficheiros de aeronave e de cenario, porque descreve um campo espacial e
uma lista de focos. E carregado com params.load_yaml, sem validacao de
esquema, e validado a mao por _validate_risk_config abaixo.
"""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import numpy as np

from src.io import params
from src.sim import battery_sizing
from src.sim import response_time
from src.sim import excursion_forward as xf

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG_LAT = math.pi / 180.0 * EARTH_RADIUS_KM


def _haversine_km(lat1_deg, lon1_deg, lat2_deg, lon2_deg):
    """Distancia de circulo maximo em km, vetorizada, entre pares de coordenadas em graus."""
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_risk_config(path) -> dict:
    """Carrega o ficheiro de risco e valida a estrutura minima que o Bloco C precisa."""
    cfg = params.load_yaml(path)
    _validate_risk_config(cfg, str(path))
    return cfg


def _validate_risk_config(cfg: dict, source: str) -> None:
    """Falha cedo com uma mensagem clara se faltar um bloco ou campo obrigatorio."""
    for block in ("domain", "risk_field", "coverage"):
        if block not in cfg:
            raise params.ParameterError(f"Ficheiro de risco {source}: falta o bloco '{block}'")

    for key in ("lat_min", "lat_max", "lon_min", "lon_max", "grid_step_deg"):
        if key not in cfg["domain"]:
            raise params.ParameterError(f"Ficheiro de risco {source}: falta domain.{key}")
    if cfg["domain"]["lat_min"] >= cfg["domain"]["lat_max"] or cfg["domain"]["lon_min"] >= cfg["domain"]["lon_max"]:
        raise params.ParameterError(f"Ficheiro de risco {source}: dominio invalido, min tem de ser menor que max")

    field = cfg["risk_field"]
    ftype = field.get("type")
    if ftype not in ("parametric", "pointfile"):
        raise params.ParameterError(
            f"Ficheiro de risco {source}: risk_field.type tem de ser 'parametric' ou 'pointfile', e '{ftype}'"
        )
    if ftype == "parametric":
        if not field.get("hotspots"):
            raise params.ParameterError(f"Ficheiro de risco {source}: risk_field.type parametric exige hotspots")
        for i, hs in enumerate(field["hotspots"]):
            for key in ("lat", "lon", "sigma_km", "weight"):
                if key not in hs:
                    raise params.ParameterError(f"Ficheiro de risco {source}: hotspot {i} sem campo '{key}'")
    if ftype == "pointfile" and "pointfile_path" not in field:
        raise params.ParameterError(f"Ficheiro de risco {source}: risk_field.type pointfile exige pointfile_path")

    for key in (
        "target_response_time_min",
        "risk_threshold",
        "covered_risk_target",
        "candidate_grid_step_deg",
        "drones_per_zone_on_station",
        "drones_per_zone_reserve",
    ):
        if key not in cfg["coverage"]:
            raise params.ParameterError(f"Ficheiro de risco {source}: falta coverage.{key}")


def build_risk_grid(cfg: dict, risk_config_path: str | Path | None = None) -> dict:
    """Amostra o campo de risco numa grelha lat-lon do dominio, normalizado a zero-um.

    Devolve um dicionario com as matrizes lat, lon, risk, e cell_area_km2,
    a area de cada celula da grelha, que diminui com o cosseno da latitude,
    mais os vetores lats e lons dos eixos. cell_area_km2 pondera cada
    celula ao contar risco, para que a cobertura nao favoreca as latitudes
    altas so por a grelha ser mais densa em area la.
    """
    d = cfg["domain"]
    step = float(d["grid_step_deg"])
    lats = np.arange(d["lat_min"], d["lat_max"] + 0.5 * step, step)
    lons = np.arange(d["lon_min"], d["lon_max"] + 0.5 * step, step)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    field = cfg["risk_field"]
    if field["type"] == "parametric":
        risk = np.full(lat_grid.shape, float(field.get("baseline", 0.0)), dtype=float)
        for hs in field["hotspots"]:
            dist = _haversine_km(lat_grid, lon_grid, hs["lat"], hs["lon"])
            risk += float(hs["weight"]) * np.exp(-0.5 * (dist / float(hs["sigma_km"])) ** 2)
    else:
        risk = _pointfile_risk(field, lat_grid, lon_grid, risk_config_path)

    demand = None
    if field["type"] == "pointfile":
        demand = _pointfile_demand(field, risk_config_path)

    risk_max = float(np.max(risk))
    if risk_max <= 0.0:
        raise params.ParameterError("Campo de risco todo nulo, nao ha nada para cobrir")
    risk = risk / risk_max

    dlat_km = step * KM_PER_DEG_LAT
    dlon_km = step * KM_PER_DEG_LAT * np.cos(np.radians(lat_grid))
    cell_area_km2 = dlat_km * dlon_km

    grid = {
        "lat": lat_grid,
        "lon": lon_grid,
        "risk": risk,
        "cell_area_km2": cell_area_km2,
        "lats": lats,
        "lons": lons,
    }
    if demand is not None:
        grid["demand"] = demand
    return grid


def _pointfile_demand(field: dict, risk_config_path) -> dict:
    """Pontos brutos do CSV, sem alisamento: a procura que a cobertura conta."""
    raw_path = Path(field["pointfile_path"])
    if not raw_path.is_absolute() and risk_config_path is not None:
        raw_path = Path(__file__).resolve().parent.parent.parent / raw_path
    with raw_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        "lat": np.array([float(r["lat"]) for r in rows]),
        "lon": np.array([float(r["lon"]) for r in rows]),
        "weight": np.array([float(r.get("weight", 1.0)) for r in rows]),
    }


def _pointfile_risk(field: dict, lat_grid, lon_grid, risk_config_path):
    """Le um CSV de colunas lat,lon,weight e espalha cada ponto por um nucleo gaussiano."""
    raw_path = Path(field["pointfile_path"])
    if not raw_path.is_absolute() and risk_config_path is not None:
        # caminho relativo a raiz do repositorio, nao ao ficheiro de risco
        raw_path = Path(__file__).resolve().parent.parent.parent / raw_path
    if not raw_path.exists():
        raise params.ParameterError(
            f"pointfile de risco nao encontrado: {raw_path}. Exportar um CSV de colunas "
            "lat,lon,weight, por exemplo os centroides das AIGP do WMS da DGT."
        )
    sigma_km = float(field.get("pointfile_sigma_km", 25.0))
    risk = np.zeros(lat_grid.shape, dtype=float)
    with raw_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lat = float(row["lat"])
            lon = float(row["lon"])
            weight = float(row.get("weight", 1.0))
            dist = _haversine_km(lat_grid, lon_grid, lat, lon)
            risk += weight * np.exp(-0.5 * (dist / sigma_km) ** 2)
    return risk


def radius_from_response_budget(
    aircraft_params: dict,
    scenario_params: dict,
    target_response_time_min: float,
    aircraft_name: str = "",
    radii_m: np.ndarray | None = None,
) -> dict:
    """Inverte o T(r) do Bloco D para o maior raio de excursao com T(r) menor ou igual ao alvo.

    Reutiliza response_time.response_time_vs_radius para uma curva de T
    contra r, monotona crescente, e interpola o raio onde T iguala o
    alvo. Se ate o menor raio da curva ja exceder o alvo, devolve esse
    menor raio e marca feasible falso. Se o alvo for tao generoso que
    nem o maior raio da curva o atinge, devolve o maior raio.
    """
    if radii_m is None:
        radii_m = np.linspace(1000.0, 50000.0, 14)

    target_s = float(target_response_time_min) * 60.0
    rows = response_time.response_time_vs_radius(
        aircraft_params, scenario_params, aircraft_name=aircraft_name, radii_m=radii_m
    )
    r_arr = np.array([row["radius_r_m"] for row in rows])
    t_arr = np.array([row["response_time_s"] for row in rows])
    order = np.argsort(r_arr)
    r_arr, t_arr = r_arr[order], t_arr[order]

    feasible = target_s >= t_arr[0]
    if not feasible:
        radius_r_m = float(r_arr[0])
    elif target_s >= t_arr[-1]:
        radius_r_m = float(r_arr[-1])
    else:
        radius_r_m = float(np.interp(target_s, t_arr, r_arr))

    response_time_at_r_s = float(np.interp(radius_r_m, r_arr, t_arr))
    return {
        "radius_r_m": radius_r_m,
        "target_response_time_s": target_s,
        "response_time_at_r_s": response_time_at_r_s,
        "response_time_at_min_radius_s": float(t_arr[0]),
        "min_radius_m": float(r_arr[0]),
        "feasible": bool(feasible),
        "curve": [{"radius_r_m": float(r), "response_time_s": float(t)} for r, t in zip(r_arr, t_arr)],
    }


def greedy_weighted_cover(grid: dict, radius_m: float, coverage_cfg: dict) -> dict:
    """Cobertura gulosa de discos de raio radius_m.

    O denominador da fracao coberta e toda a procura. Se a grelha traz
    "demand" (pointfile), sao os pontos brutos do CSV, em hectares
    ardidos, e as estacoes candidatas ficam a menos de
    station_max_distance_km de um ponto. Senao sao todas as celulas da
    grelha, risco vezes area, e risk_threshold so restringe onde se
    podem colocar estacoes. Para quando atinge covered_risk_target ou
    nenhum candidato acrescenta cobertura.
    """
    threshold = float(coverage_cfg["risk_threshold"])
    covered_target = float(coverage_cfg["covered_risk_target"])
    step_c = float(coverage_cfg["candidate_grid_step_deg"])
    radius_km = float(radius_m) / 1000.0

    risk = grid["risk"]
    demand = grid.get("demand")
    if demand is not None:
        d_lat, d_lon, d_weight = demand["lat"], demand["lon"], demand["weight"]
        max_station_km = float(coverage_cfg.get("station_max_distance_km", 10.0))
    else:
        d_lat = grid["lat"].ravel()
        d_lon = grid["lon"].ravel()
        d_weight = (risk * grid["cell_area_km2"]).ravel()
    total_weight = float(d_weight.sum())

    lats = grid["lats"]
    lons = grid["lons"]
    clats = np.arange(lats[0], lats[-1] + 0.5 * step_c, step_c)
    clons = np.arange(lons[0], lons[-1] + 0.5 * step_c, step_c)
    candidates = []
    for clat in clats:
        i = int(np.clip(np.round((clat - lats[0]) / (lats[1] - lats[0])), 0, len(lats) - 1))
        for clon in clons:
            j = int(np.clip(np.round((clon - lons[0]) / (lons[1] - lons[0])), 0, len(lons) - 1))
            if demand is not None:
                allowed = bool(np.min(_haversine_km(d_lat, d_lon, clat, clon)) <= max_station_km)
            else:
                allowed = bool(risk[i, j] >= threshold)
            if allowed:
                candidates.append((float(clat), float(clon)))
    if not candidates:
        raise params.ParameterError("Nenhum local de estacao admissivel para este campo de risco")

    covered = np.zeros(d_weight.shape, dtype=bool)
    centres = []
    while True:
        covered_weight = float(d_weight[covered].sum())
        if total_weight > 0.0 and covered_weight / total_weight >= covered_target:
            break
        best_gain = 0.0
        best_idx = -1
        best_newly = None
        for idx, (clat, clon) in enumerate(candidates):
            dist = _haversine_km(d_lat, d_lon, clat, clon)
            newly = (dist <= radius_km) & ~covered
            gain = float(d_weight[newly].sum())
            if gain > best_gain:
                best_gain, best_idx, best_newly = gain, idx, newly
        if best_idx < 0 or best_gain <= 0.0:
            break
        clat, clon = candidates.pop(best_idx)
        covered |= best_newly
        centres.append({"lat": clat, "lon": clon, "covered_weight_gain": best_gain})

    covered_weight = float(d_weight[covered].sum())
    covered_fraction = covered_weight / total_weight if total_weight > 0.0 else 0.0

    # Atribui cada celula de procura coberta ao centro de zona mais proximo,
    # para dar o risco coberto por zona no resumo.
    if centres:
        centre_lat = np.array([c["lat"] for c in centres])
        centre_lon = np.array([c["lon"] for c in centres])
        for c in centres:
            c["covered_risk_weight"] = 0.0
        cov_idx = np.where(covered)[0]
        for k in cov_idx:
            dist = _haversine_km(d_lat[k], d_lon[k], centre_lat, centre_lon)
            nearest = int(np.argmin(dist))
            centres[nearest]["covered_risk_weight"] += float(d_weight[k])

    return {
        "radius_r_m": float(radius_m),
        "num_zones_m": len(centres),
        "centres": centres,
        "total_risk_weight": total_weight,
        "covered_risk_weight": covered_weight,
        "covered_risk_fraction": covered_fraction,
        "covered_risk_target": covered_target,
        "risk_threshold": threshold,
        "reached_target": bool(covered_fraction >= covered_target),
    }


def synthesize_fleet(cover_result: dict, coverage_cfg: dict, night_excursion_capacity: int | None) -> dict:
    """Numero de drones N a partir do numero de zonas M, com partilha de carga noturna.

    night_excursion_capacity e a capacidade de excursoes noturnas POR
    DRONE, do Bloco D, ao raio r derivado: quantas excursoes noturnas
    completas a margem de persistencia diaria de um drone cobre. Uma zona
    com k drones em estacao cobre, por partilha de carga entre eles,
    k vezes essa capacidade de excursoes numa noite. Por isso a estacao
    de cada zona e dimensionada para cobrir expected_night_excursions_per_zone:

        drones em estacao = max(baseline operacional,
                                ceil(expected_night / capacidade_por_drone))

    Se a capacidade por drone ao raio r for zero, nenhum drone atravessa
    a noite com margem para excursoes, e nenhum tamanho de frota o
    resolve: assinala-se night_operations_infeasible_at_r e a estacao
    fica no baseline operacional, cobertura so de dia.

    A reserva por zona, drones_per_zone_reserve, cobre manutencao e
    indisponibilidade, e somada a estacao ja dimensionada. N total e M
    vezes a soma.
    """
    baseline_on_station = int(coverage_cfg["drones_per_zone_on_station"])
    reserve = int(coverage_cfg["drones_per_zone_reserve"])
    expected_night = coverage_cfg.get("expected_night_excursions_per_zone")
    m = cover_result["num_zones_m"]

    night_ops_infeasible = False
    on_station_for_night = baseline_on_station
    if expected_night is not None and night_excursion_capacity is not None:
        if night_excursion_capacity >= 1:
            on_station_for_night = int(math.ceil(expected_night / night_excursion_capacity))
        else:
            night_ops_infeasible = True

    on_station = max(baseline_on_station, on_station_for_night)
    drones_per_zone = on_station + reserve
    zone_night_capacity = on_station * int(night_excursion_capacity or 0)

    return {
        "num_zones_m": m,
        "drones_per_zone": drones_per_zone,
        "drones_per_zone_on_station": on_station,
        "drones_per_zone_on_station_baseline": baseline_on_station,
        "drones_per_zone_on_station_for_night_sharing": on_station_for_night,
        "drones_per_zone_reserve": reserve,
        "num_drones_n": m * drones_per_zone,
        "night_excursion_capacity_per_drone_at_r": night_excursion_capacity,
        "expected_night_excursions_per_zone": expected_night,
        "zone_night_excursion_capacity": zone_night_capacity,
        "night_operations_infeasible_at_r": night_ops_infeasible,
        # Retrocompatibilidade: agora so verdadeiro quando nem dimensionar a
        # frota resolve, isto e, quando a capacidade por drone ao raio r e zero.
        "night_capacity_shortfall": night_ops_infeasible,
    }


def run_coverage_study(
    aircraft_params: dict,
    scenario_params: dict,
    risk_cfg: dict,
    aircraft_name: str = "",
    risk_config_path: str | Path | None = None,
) -> dict:
    """Corre a cadeia completa do Bloco C e devolve um dicionario com todos os resultados."""
    coverage_cfg = risk_cfg["coverage"]

    grid = build_risk_grid(risk_cfg, risk_config_path=risk_config_path)

    radius_result = radius_from_response_budget(
        aircraft_params,
        scenario_params,
        coverage_cfg["target_response_time_min"],
        aircraft_name=aircraft_name,
    )
    radius_m = radius_result["radius_r_m"]

    # Capacidade de excursoes noturnas ao raio derivado, do Bloco D, a
    # velocidade de dash nominal do cenario. Precisa da margem de
    # persistencia diaria da Fase zero, calculada uma vez.
    persistence_margin_j = battery_sizing._daily_persistence_margin_j(
        aircraft_params, scenario_params, aircraft_name=aircraft_name
    )
    scenario_at_r = copy.deepcopy(scenario_params)
    scenario_at_r["excursion"]["radius_r"]["value"] = radius_m
    sc = xf._scenario_constants(scenario_at_r)
    rc = response_time._response_scenario_constants(scenario_at_r)
    envelope = response_time._aircraft_envelope(aircraft_params, aircraft_name=aircraft_name)
    nominal_dash = float(np.clip(rc["dash_speed_fraction"] * envelope["v_max"], sc["speed_v_loiter"], envelope["v_max"]))
    night_breakdown = response_time.response_time_breakdown(
        aircraft_params,
        scenario_at_r,
        nominal_dash,
        aircraft_name=aircraft_name,
        persistence_margin_j=persistence_margin_j,
    )
    night_capacity = night_breakdown["night_excursion_capacity"]

    cover_result = greedy_weighted_cover(grid, radius_m, coverage_cfg)
    fleet = synthesize_fleet(cover_result, coverage_cfg, night_capacity)

    risk_meta = risk_cfg.get("meta", {})
    return {
        "aircraft": aircraft_name,
        "risk_config": risk_meta.get("name", ""),
        "risk_field_type": risk_cfg["risk_field"]["type"],
        "risk_source": risk_meta.get("source", ""),
        "radius": radius_result,
        "coverage": cover_result,
        "fleet": fleet,
        "night_excursion_breakdown_at_r": night_breakdown,
        "daily_persistence_margin_j": float(persistence_margin_j),
        "grid": grid,
    }


def _circle_lat_lon(clat: float, clon: float, radius_km: float, n: int = 120):
    """Pontos de um circulo de raio radius_km em torno de (clat, clon), em graus."""
    ang = np.linspace(0.0, 2.0 * np.pi, n)
    dlat = (radius_km / KM_PER_DEG_LAT) * np.cos(ang)
    dlon = (radius_km / (KM_PER_DEG_LAT * math.cos(math.radians(clat)))) * np.sin(ang)
    return clon + dlon, clat + dlat


def _write_outputs(result: dict, run_dir: Path, aircraft_name: str, risk_name: str) -> None:
    """Escreve o mapa, a tabela de zonas e o resumo com r, M e N."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = result["grid"]
    cover = result["coverage"]
    radius_km = cover["radius_r_m"] / 1000.0

    with open(run_dir / "zonas.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["zona", "lat", "lon", "covered_risk_weight", "covered_weight_gain"])
        for i, c in enumerate(cover["centres"], start=1):
            writer.writerow([i, c["lat"], c["lon"], c.get("covered_risk_weight", ""), c["covered_weight_gain"]])

    fig, ax = plt.subplots(figsize=(7, 9))
    extent = [grid["lons"][0], grid["lons"][-1], grid["lats"][0], grid["lats"][-1]]
    im = ax.imshow(grid["risk"], origin="lower", extent=extent, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Risco de incendio normalizado")

    for c in cover["centres"]:
        cx, cy = _circle_lat_lon(c["lat"], c["lon"], radius_km)
        ax.plot(cx, cy, color="tab:blue", linewidth=0.8, alpha=0.7)
        ax.plot(c["lon"], c["lat"], marker="o", color="tab:blue", markersize=4)

    ax.set_xlabel("Longitude [graus]")
    ax.set_ylabel("Latitude [graus]")
    ax.set_title(
        f"Bloco C, cobertura ponderada por risco, {aircraft_name}\n"
        f"r = {radius_km:.1f} km, M = {cover['num_zones_m']} zonas, "
        f"risco coberto {100.0 * cover['covered_risk_fraction']:.1f}%"
    )
    fig.tight_layout()
    fig.savefig(run_dir / "mapa_cobertura.png", dpi=150)
    plt.close(fig)

    radius = result["radius"]
    fleet = result["fleet"]
    risk_field_type = result.get("risk_field_type", "parametric")
    if risk_field_type == "pointfile":
        risk_source = result.get("risk_source", "")
        suffix = f" Fonte: {risk_source}." if risk_source else ""
        risk_note = (
            "O campo de risco vem de DADOS REAIS (pointfile), ver a nota de cabecalho do "
            "ficheiro de risco." + suffix
        )
    else:
        risk_note = "O campo de risco e ILUSTRATIVO (parametrico), ver a nota de cabecalho do ficheiro de risco."
    summary = {
        "aircraft": aircraft_name,
        "risk_config": risk_name,
        "risk_field_type": risk_field_type,
        "risk_source": result.get("risk_source", ""),
        "note": (
            "N drones em M zonas para cobrir Portugal continental ponderado por risco de "
            "incendio, com resposta em menos de T minutos. r deriva do orcamento de tempo de "
            "resposta pela inversao do T(r) do Bloco D; M da cobertura gulosa de discos de raio "
            "r ponderada por risco; N e M vezes os drones por zona. " + risk_note
        ),
        "target_response_time_min": radius["target_response_time_s"] / 60.0,
        "radius_r_m": radius["radius_r_m"],
        "radius_r_km": radius["radius_r_m"] / 1000.0,
        "response_time_at_r_min": radius["response_time_at_r_s"] / 60.0,
        "response_time_budget_feasible": radius["feasible"],
        "num_zones_m": fleet["num_zones_m"],
        "num_drones_n": fleet["num_drones_n"],
        "drones_per_zone": fleet["drones_per_zone"],
        "drones_per_zone_on_station": fleet["drones_per_zone_on_station"],
        "drones_per_zone_on_station_baseline": fleet["drones_per_zone_on_station_baseline"],
        "drones_per_zone_reserve": fleet["drones_per_zone_reserve"],
        "covered_risk_fraction": cover["covered_risk_fraction"],
        "covered_risk_target": cover["covered_risk_target"],
        "reached_coverage_target": cover["reached_target"],
        "night_excursion_capacity_per_drone_at_r": fleet["night_excursion_capacity_per_drone_at_r"],
        "expected_night_excursions_per_zone": fleet["expected_night_excursions_per_zone"],
        "zone_night_excursion_capacity": fleet["zone_night_excursion_capacity"],
        "night_operations_infeasible_at_r": fleet["night_operations_infeasible_at_r"],
        "night_capacity_shortfall": fleet["night_capacity_shortfall"],
        "fleet_sizing_note": (
            "A estacao de cada zona e dimensionada para cobrir "
            f"{fleet['expected_night_excursions_per_zone']} excursoes noturnas por zona por "
            f"partilha de carga: {fleet['drones_per_zone_on_station']} drones em estacao "
            f"(baseline {fleet['drones_per_zone_on_station_baseline']}, requisito noturno "
            f"{fleet['drones_per_zone_on_station_for_night_sharing']}) mais "
            f"{fleet['drones_per_zone_reserve']} de reserva, cada drone com capacidade de "
            f"{fleet['night_excursion_capacity_per_drone_at_r']} excursoes noturnas ao raio r."
            if not fleet["night_operations_infeasible_at_r"]
            else (
                "Ao raio r nenhum drone atravessa a noite com margem para excursoes "
                "(capacidade por drone zero): nenhum tamanho de frota sustenta operacao "
                "noturna neste raio. A frota fica dimensionada so para cobertura de dia."
            )
        ),
        "daily_persistence_margin_j": result["daily_persistence_margin_j"],
        "zones": [
            {"lat": c["lat"], "lon": c["lon"], "covered_risk_weight": c.get("covered_risk_weight")}
            for c in cover["centres"]
        ],
        "radius_curve": radius["curve"],
    }
    with open(run_dir / "resumo_cobertura.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Resultados escritos em {run_dir}")
    print(
        f"r = {radius['radius_r_m'] / 1000.0:.1f} km "
        f"(T ao raio {radius['response_time_at_r_s'] / 60.0:.1f} min, alvo {radius['target_response_time_s'] / 60.0:.0f} min), "
        f"M = {fleet['num_zones_m']} zonas, N = {fleet['num_drones_n']} drones, "
        f"risco coberto {100.0 * cover['covered_risk_fraction']:.1f}%"
    )
    if not radius["feasible"]:
        print(
            "AVISO: nem o menor raio da curva cumpre o orcamento de tempo de resposta, "
            f"T minimo {radius['response_time_at_min_radius_s'] / 60.0:.1f} min. r fixado no menor raio."
        )
    print(
        f"  drones por zona: {fleet['drones_per_zone_on_station']} em estacao "
        f"(baseline {fleet['drones_per_zone_on_station_baseline']}, requisito noturno "
        f"{fleet['drones_per_zone_on_station_for_night_sharing']}) + "
        f"{fleet['drones_per_zone_reserve']} reserva; "
        f"capacidade de excursoes noturnas {fleet['night_excursion_capacity_per_drone_at_r']}/drone, "
        f"{fleet['zone_night_excursion_capacity']}/zona vs {fleet['expected_night_excursions_per_zone']} esperadas."
    )
    if fleet["night_operations_infeasible_at_r"]:
        print(
            "AVISO: ao raio r nenhum drone atravessa a noite com margem para excursoes; "
            "nenhum tamanho de frota sustenta operacao noturna a este raio, so cobertura de dia."
        )


def main(argv=None) -> Path:
    """Ponto de entrada de linha de comando: corre o estudo de cobertura e guarda os resultados.

    Exemplo, a partir da raiz do repositorio:

        python -m src.sim.coverage --aircraft atlantiksolar --scenario excursao_base --risk portugal_parametrico
    """
    import argparse

    from src.run import RESULTS_DIR, _aircraft_path, _risk_path, _scenario_path

    parser = argparse.ArgumentParser(description="Bloco C, cobertura nacional ponderada por risco de incendio")
    parser.add_argument("--aircraft", required=True, help="leeuav, atlantiksolar, ou caminho para um YAML de aeronave")
    parser.add_argument("--scenario", required=True, help="nome do cenario em config/scenario, ou caminho direto")
    parser.add_argument("--risk", required=True, help="nome do ficheiro de risco em config/risco, ou caminho direto")
    args = parser.parse_args(argv)

    aircraft_params = params.load_aircraft_params(_aircraft_path(args.aircraft))
    scenario_params = params.load_scenario_params(_scenario_path(args.scenario))
    risk_path = _risk_path(args.risk)
    risk_cfg = load_risk_config(risk_path)
    aircraft_name = aircraft_params.get("aircraft", {}).get("name", args.aircraft)

    result = run_coverage_study(
        aircraft_params, scenario_params, risk_cfg, aircraft_name=aircraft_name, risk_config_path=risk_path
    )

    aircraft_tag = Path(args.aircraft).stem
    scenario_tag = Path(args.scenario).stem
    risk_tag = Path(args.risk).stem
    run_dir = RESULTS_DIR / f"{aircraft_tag}_{scenario_tag}_{risk_tag}_cobertura"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(result, run_dir, aircraft_name, risk_tag)
    return run_dir


if __name__ == "__main__":
    main()

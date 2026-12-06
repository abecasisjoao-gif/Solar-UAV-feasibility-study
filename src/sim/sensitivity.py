"""Sensibilidade do numero de zonas e de drones aos pressupostos, incluindo vento de frente.

O vento nao entra na dinamica do motor. Aqui entra so como correcao
cinematica do troco de ida: distancia no solo = distancia no ar menos
vento vezes tempo. A capacidade noturna calcula-se ao raio sem vento,
porque o orcamento de tempo, e portanto a distancia voada no ar na ida,
e o mesmo. Nao inclui o efeito do vento sobre a permanencia na estacao.

    python -m src.sim.sensitivity
"""
from __future__ import annotations

import copy
import csv

import numpy as np

from src.io import params
from src.sim import coverage, excursion_forward as xf, response_time

# raio auxiliar, muito maior do que o alcancavel dentro do orcamento
_PROBE_RADIUS_M = 60000.0


def radius_with_headwind(aircraft, scenario, target_min: float, headwind_m_s: float) -> float:
    """Maior distancia no solo, em metros, alcancada dentro do orcamento com vento de frente."""
    probe = copy.deepcopy(scenario)
    probe["excursion"]["radius_r"]["value"] = _PROBE_RADIUS_M
    ac = xf._aircraft_constants(aircraft)
    sc = xf._scenario_constants(probe)
    rc = response_time._response_scenario_constants(probe)
    v_max = response_time._aircraft_envelope(aircraft)["v_max"]
    dash = float(np.clip(rc["dash_speed_fraction"] * v_max, sc["speed_v_loiter"], v_max))
    result = xf.simulate_excursion(
        aircraft, probe, control_profile=response_time.dash_control_profile(ac, sc, dash), n_report=2000
    )
    t = target_min * 60.0 - rc["command_latency_s"]
    air_distance = float(np.interp(t, result["t"], result["x"]))
    return max(air_distance - headwind_m_s * t, 0.0)


# nome do desvio -> (ficheiro, bloco, campo)
_OVERRIDES = {
    "target": ("risk", "coverage", "covered_risk_target"),
    "expected_night": ("risk", "coverage", "expected_night_excursions_per_zone"),
    "spare": ("risk", "coverage", "drones_per_zone_reserve"),
    "load_w": ("scenario", "system", "constant_load_power"),
    "kc": ("scenario", "solar_environment", "clearness_index_kc"),
    "derate": ("aircraft", "solar", "temperature_derate"),
    "conversion": ("aircraft", "solar", "conversion"),
    "mismatch": ("aircraft", "solar", "mismatch_wiring"),
    "power_max": ("aircraft", "propulsion", "power_max"),
}


def fleet_case(aircraft, scenario, risk_cfg, risk_path, headwind: float = 0.0, **overrides) -> dict:
    """Um caso completo r, M, N, com os pressupostos indicados alterados."""
    files = {"aircraft": copy.deepcopy(aircraft), "scenario": copy.deepcopy(scenario), "risk": copy.deepcopy(risk_cfg)}
    for name, value in overrides.items():
        file, block, field = _OVERRIDES[name]
        if file == "risk":
            files[file][block][field] = value
        else:
            files[file][block][field]["value"] = value
    ac, sc, risk = files["aircraft"], files["scenario"], files["risk"]
    cfg = risk["coverage"]

    still = coverage.radius_from_response_budget(ac, sc, cfg["target_response_time_min"])["radius_r_m"]
    r = still if headwind == 0.0 else radius_with_headwind(ac, sc, cfg["target_response_time_min"], headwind)

    at_r = copy.deepcopy(sc)
    at_r["excursion"]["radius_r"]["value"] = still
    v_max = response_time._aircraft_envelope(ac)["v_max"]
    dash = response_time._response_scenario_constants(at_r)["dash_speed_fraction"] * v_max
    night = response_time.response_time_breakdown(ac, at_r, dash)

    out = {
        "r_km": r / 1000.0,
        "night_margin_wh": night["daily_persistence_margin_j"] / 3600.0,
        "excursion_wh": night["excursion_energy_j"] / 3600.0,
        "night_capacity": night["night_excursion_capacity"],
    }
    if r <= 0.0:
        return {**out, "M": None, "N": None, "covered": 0.0, "night_infeasible": True}
    cover = coverage.greedy_weighted_cover(coverage.build_risk_grid(risk, risk_config_path=risk_path), r, cfg)
    fleet = coverage.synthesize_fleet(cover, cfg, out["night_capacity"])
    return {
        **out,
        "M": fleet["num_zones_m"],
        "N": fleet["num_drones_n"],
        "covered": cover["covered_risk_fraction"],
        "night_infeasible": fleet["night_operations_infeasible_at_r"],
    }


CASES = (
    [("baseline", {})]
    + [(f"target={v}", {"target": v}) for v in (0.5, 0.8, 0.9)]
    + [(f"expected_night={v}", {"expected_night": v}) for v in (1, 4)]
    + [(f"spare={v}", {"spare": v}) for v in (0, 2)]
    + [(f"load_w={v}", {"load_w": v}) for v in (3.0, 8.0)]
    + [("derate=0.85", {"derate": 0.85}), ("conversion=0.88", {"conversion": 0.88}),
       ("mismatch=0.94", {"mismatch": 0.94})]
    + [(f"power_max={v}", {"power_max": v}) for v in (120.0, 200.0)]
    + [(f"kc={v}", {"kc": v}) for v in (0.9, 0.8, 0.6)]
    + [(f"headwind={v}", {"headwind": v}) for v in (3.0, 6.0, 9.0)]
)


def main() -> None:
    from src.run import RESULTS_DIR, _aircraft_path, _risk_path, _scenario_path

    aircraft = params.load_aircraft_params(_aircraft_path("atlantiksolar"))
    scenario = params.load_scenario_params(_scenario_path("excursao_base"))
    risk_path = _risk_path("portugal_icnf_areaardida")
    risk_cfg = coverage.load_risk_config(risk_path)

    rows = []
    for label, kwargs in CASES:
        rows.append({"case": label, **fleet_case(aircraft, scenario, risk_cfg, risk_path, **kwargs)})
        print(rows[-1], flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "sensibilidade.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

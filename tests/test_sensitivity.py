from pathlib import Path

import numpy as np
import pytest

from src.io import params
from src.sim import coverage, sensitivity

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def inputs():
    return (
        params.load_aircraft_params(ROOT / "config" / "aircraft" / "atlantiksolar.yaml"),
        params.load_scenario_params(ROOT / "config" / "scenario" / "excursao_base.yaml"),
    )


def test_zero_wind_matches_budget_inversion(inputs):
    r = sensitivity.radius_with_headwind(*inputs, 20.0, 0.0)
    ref = coverage.radius_from_response_budget(*inputs, 20.0)["radius_r_m"]
    assert r == pytest.approx(ref, rel=0.03)


def test_headwind_shrinks_radius(inputs):
    radii = [sensitivity.radius_with_headwind(*inputs, 20.0, w) for w in (0.0, 3.0, 6.0)]
    assert radii[0] > radii[1] > radii[2] > 0.0


def test_headwind_above_airspeed_gives_zero(inputs):
    assert sensitivity.radius_with_headwind(*inputs, 20.0, 25.0) == 0.0

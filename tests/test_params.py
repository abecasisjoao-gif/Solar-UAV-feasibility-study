"""Testes do carregamento e validacao de parametros YAML.

Verifica que os dois ficheiros de aeronave, leeuav.yaml e
atlantiksolar.yaml, sao estruturalmente identicos e validos, e que o
validador falha cedo com mensagem clara perante inconsistencias.
"""
from pathlib import Path

import pytest

from src.io import params, schema

ROOT = Path(__file__).resolve().parent.parent
AIRCRAFT_DIR = ROOT / "config" / "aircraft"
SCENARIO_DIR = ROOT / "config" / "scenario"

LEEUAV_PATH = AIRCRAFT_DIR / "leeuav.yaml"
ATLANTIKSOLAR_PATH = AIRCRAFT_DIR / "atlantiksolar.yaml"


def test_aircraft_files_exist():
    assert LEEUAV_PATH.exists()
    assert ATLANTIKSOLAR_PATH.exists()


def test_aircraft_files_load_and_validate_structure():
    leeuav = params.load_aircraft_params(LEEUAV_PATH)
    atlantiksolar = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    assert isinstance(leeuav, dict)
    assert isinstance(atlantiksolar, dict)


def test_aircraft_pair_is_structurally_identical():
    # Nao deve levantar excecao: mesmos campos, mesmos nomes, mesmas unidades.
    params.validate_aircraft_pair(LEEUAV_PATH, ATLANTIKSOLAR_PATH)


def test_aircraft_pair_detects_missing_field():
    data_a = params.load_aircraft_params(LEEUAV_PATH)
    data_b = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    del data_b["mass"]["total_mass"]

    shape_a = schema.extract_shape(data_a)
    shape_b = schema.extract_shape(data_b)
    errors = schema.compare_shapes(shape_a, shape_b, "leeuav", "atlantiksolar")

    assert any("mass.total_mass" in e for e in errors)


def test_aircraft_pair_detects_unit_mismatch():
    data_a = params.load_aircraft_params(LEEUAV_PATH)
    data_b = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    data_b["geometry"]["wingspan"]["units"] = "ft"

    shape_a = schema.extract_shape(data_a)
    shape_b = schema.extract_shape(data_b)
    errors = schema.compare_shapes(shape_a, shape_b, "leeuav", "atlantiksolar")

    assert any("geometry.wingspan" in e and "unidades diferentes" in e for e in errors)


def test_invalid_leaf_structure_fails_early():
    with pytest.raises(schema.SchemaError):
        schema.validate_leaf_structure({"campo": {"value": 1.0, "units": "m"}})


def test_require_value_raises_for_provisional_field():
    # Campo por preencher, value a null, deve falhar cedo. Usa-se um campo
    # sintetico em vez de um campo do YAML real, para o teste nao partir a
    # medida que os campos provisorios das aeronaves vao sendo preenchidos.
    provisorio = {
        "aerodynamics": {"cd0": {"value": None, "units": "dimensionless", "source": "PROVISORIO, a preencher"}}
    }
    with pytest.raises(params.ParameterError):
        params.require_value(provisorio, "aerodynamics.cd0", aircraft_name="TESTE")


def test_require_value_returns_value_and_units_for_filled_field():
    leeuav = params.load_aircraft_params(LEEUAV_PATH)
    value, units = params.require_value(leeuav, "geometry.wingspan")
    assert value == 5.0
    assert units == "m"


def test_dimensionless_units_translate_to_none():
    atlantiksolar = params.load_aircraft_params(ATLANTIKSOLAR_PATH)
    value, units = params.require_value(atlantiksolar, "solar.cell_efficiency")
    assert value == pytest.approx(0.235)
    assert units is None


def test_scenario_files_load_and_validate_structure():
    for scenario_file in SCENARIO_DIR.glob("*.yaml"):
        data = params.load_scenario_params(scenario_file)
        assert isinstance(data, dict)


def test_missing_file_raises_clear_error():
    with pytest.raises(params.ParameterError):
        params.load_aircraft_params(AIRCRAFT_DIR / "nao_existe.yaml")

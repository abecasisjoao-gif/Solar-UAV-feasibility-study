"""Carregamento e validacao de ficheiros de parametros YAML de aeronave e de cenario.

Todos os parametros da aeronave e do cenario entram por ficheiro YAML,
nenhum valor de aeronave fica cravado no codigo. Este modulo carrega os
ficheiros, valida a sua estrutura e expoe funcoes auxiliares para o
resto do motor consumir campos com unidades explicitas.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.io import schema

UNITLESS_TOKEN = "dimensionless"


class ParameterError(Exception):
    """Erro ao carregar ou consumir parametros de aeronave ou de cenario."""


def load_yaml(path) -> dict:
    """Le um ficheiro YAML e devolve o dicionario correspondente.

    Falha cedo se o ficheiro nao existir ou nao contiver um mapa no
    nivel de topo.
    """
    path = Path(path)
    if not path.exists():
        raise ParameterError(f"Ficheiro de parametros nao encontrado: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ParameterError(f"Ficheiro de parametros vazio ou mal formado: {path}")
    return data


def load_aircraft_params(path) -> dict:
    """Carrega e valida a estrutura de um ficheiro de parametros de aeronave."""
    data = load_yaml(path)
    try:
        schema.validate_leaf_structure(data)
    except schema.SchemaError as exc:
        raise ParameterError(f"Estrutura invalida em {path}: {exc}") from exc
    return data


def load_scenario_params(path) -> dict:
    """Carrega e valida a estrutura de um ficheiro de parametros de cenario."""
    data = load_yaml(path)
    try:
        schema.validate_leaf_structure(data)
    except schema.SchemaError as exc:
        raise ParameterError(f"Estrutura invalida em {path}: {exc}") from exc
    return data


def validate_aircraft_pair(path_a, path_b) -> None:
    """Garante que dois ficheiros de aeronave tem exatamente os mesmos campos e unidades.

    Falha cedo com uma mensagem clara caso falte um campo de um lado ou
    caso as unidades declaradas nao coincidam entre as duas aeronaves.
    Os valores concretos podem diferir livremente, incluindo campos por
    preencher com value a null.
    """
    data_a = load_aircraft_params(path_a)
    data_b = load_aircraft_params(path_b)
    shape_a = schema.extract_shape(data_a)
    shape_b = schema.extract_shape(data_b)
    errors = schema.compare_shapes(shape_a, shape_b, str(path_a), str(path_b))
    if errors:
        message = "\n".join(f"  - {e}" for e in errors)
        raise ParameterError(
            f"Os ficheiros de aeronave nao sao estruturalmente identicos:\n{message}"
        )


def get_field(params: dict, dotted_path: str) -> dict:
    """Devolve o no folha, com value, units e source, no caminho pontuado indicado."""
    node = params
    parts = dotted_path.split(".")
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            caminho_ate_aqui = ".".join(parts[: i + 1])
            raise ParameterError(f"Campo '{dotted_path}' nao encontrado, falha em '{caminho_ate_aqui}'")
        node = node[part]
    if not schema.is_leaf(node):
        raise ParameterError(f"Campo '{dotted_path}' nao e um campo folha valido")
    return node


def require_value(params: dict, dotted_path: str, aircraft_name: str = "") -> tuple:
    """Devolve (valor, unidades) de um campo, falhando cedo se estiver por preencher.

    Usado ao montar o problema de otimizacao. Um campo com value a null
    significa que o utilizador ainda nao substituiu um valor PROVISORIO
    pelo valor real, e essa fase nao pode arrancar sem ele. As unidades
    devolvidas estao prontas a usar diretamente em add_input, add_output
    ou set_val do OpenMDAO, com dimensionless traduzido para None.
    """
    node = get_field(params, dotted_path)
    if node["value"] is None:
        prefixo = f"[{aircraft_name}] " if aircraft_name else ""
        raise ParameterError(
            f"{prefixo}Campo '{dotted_path}' esta por preencher (PROVISORIO). "
            f"Fonte indicada no YAML: {node['source']}"
        )
    units = node["units"]
    if units == UNITLESS_TOKEN:
        units = None
    return node["value"], units

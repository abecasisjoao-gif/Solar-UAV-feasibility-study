"""Esquema estrutural dos ficheiros de parametros YAML.

Define a forma esperada de um ficheiro de parametros, aeronave ou cenario.
Um campo folha e um mapa com exatamente as chaves value, units e source.
Qualquer outro mapa e um nivel de agrupamento e a estrutura desce
recursivamente ate encontrar campos folha. Este modulo nao conhece nomes
de campos concretos, funciona sobre qualquer ficheiro que respeite a
convencao value, units, source.
"""
from __future__ import annotations

LEAF_KEYS = {"value", "units", "source"}
METADATA_UNIT = "metadata"


class SchemaError(Exception):
    """Erro de estrutura num ficheiro de parametros."""


def is_leaf(node) -> bool:
    """Indica se um no da arvore YAML e um campo folha tecnico valido, com value, units e source."""
    return isinstance(node, dict) and set(node.keys()) == LEAF_KEYS


def is_metadata_leaf(node) -> bool:
    """Indica se um no e um campo folha de metadados livres, como um nome ou uma descricao.

    Estes campos nao tem unidades fisicas associadas, por exemplo
    aircraft.name ou scenario.description, e sao escalares simples em vez
    de mapas com value, units e source.
    """
    return isinstance(node, (str, int, float, bool)) or node is None


def validate_leaf_structure(node, path: str = "") -> None:
    """Verifica recursivamente que todo o campo folha tecnico tem exatamente value, units e source.

    Campos de metadados, escalares simples como um nome ou uma descricao,
    sao aceites sem essa estrutura. Levanta SchemaError com o caminho
    pontuado do campo problematico assim que encontra um no que nao e
    nem um campo folha valido, nem um campo de metadados, nem um mapa de
    agrupamento.
    """
    if isinstance(node, dict):
        keys = set(node.keys())
        if keys == LEAF_KEYS:
            return
        if keys & LEAF_KEYS:
            missing = sorted(LEAF_KEYS - keys)
            extra = sorted(keys - LEAF_KEYS)
            detalhe = []
            if missing:
                detalhe.append(f"em falta: {missing}")
            if extra:
                detalhe.append(f"chaves inesperadas: {extra}")
            raise SchemaError(
                f"Campo '{path}' parece ser um campo folha mas esta incompleto, {', '.join(detalhe)}"
            )
        for key, child in node.items():
            child_path = f"{path}.{key}" if path else str(key)
            validate_leaf_structure(child, child_path)
        return
    if is_metadata_leaf(node):
        return
    raise SchemaError(
        f"Estrutura inesperada em '{path}', esperava um mapa de agrupamento, "
        f"um campo folha com value, units e source, ou um campo de metadados"
    )


def extract_shape(node, path: str = "") -> dict:
    """Devolve um dicionario que mapeia o caminho pontuado de cada campo folha para a sua unidade.

    Usado para comparar dois ficheiros de parametros ao nivel da forma,
    nomes de campos e unidades, ignorando os valores concretos. Campos de
    metadados entram com a unidade especial "metadata".
    """
    shape: dict[str, str] = {}
    if is_leaf(node):
        shape[path] = node["units"]
        return shape
    if isinstance(node, dict):
        for key, child in node.items():
            child_path = f"{path}.{key}" if path else str(key)
            shape.update(extract_shape(child, child_path))
        return shape
    if is_metadata_leaf(node):
        shape[path] = METADATA_UNIT
        return shape
    raise SchemaError(f"Estrutura inesperada em '{path}', esperava um mapa ou um campo folha")


def compare_shapes(shape_a: dict, shape_b: dict, name_a: str = "ficheiro A", name_b: str = "ficheiro B") -> list[str]:
    """Compara dois mapas de caminho para unidade e devolve a lista de diferencas encontradas.

    Lista de mensagens em portugues, uma por diferenca, incluindo campos
    presentes apenas de um lado e campos com unidades diferentes. Lista
    vazia significa que os dois ficheiros sao estruturalmente identicos.
    """
    errors: list[str] = []
    keys_a, keys_b = set(shape_a), set(shape_b)
    for key in sorted(keys_a - keys_b):
        errors.append(f"Campo '{key}' existe em {name_a} mas nao em {name_b}")
    for key in sorted(keys_b - keys_a):
        errors.append(f"Campo '{key}' existe em {name_b} mas nao em {name_a}")
    for key in sorted(keys_a & keys_b):
        if shape_a[key] != shape_b[key]:
            errors.append(
                f"Campo '{key}' tem unidades diferentes: {name_a} usa '{shape_a[key]}', {name_b} usa '{shape_b[key]}'"
            )
    return errors

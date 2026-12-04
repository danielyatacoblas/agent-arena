"""Checks de salida estructurada: JSON válido, esquema y campos esperados."""

from __future__ import annotations

import json
from typing import Any, cast

from arena.evals.models import CheckResult, CheckSpec, EvalTask
from arena.evals.scorers._util import MISSING, extract_json, get_path, result, short, values_equal
from arena.trace.schema import RunTrace

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _is_type(value: Any, name: str) -> bool:
    expected = _TYPES.get(name)
    if expected is None:
        raise ValueError(f"tipo JSON Schema no soportado: {name}")
    if isinstance(value, bool) and name != "boolean":
        return False
    return isinstance(value, expected)


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validador recursivo mínimo de JSON Schema.

    Soporta ``type`` (string o lista), ``enum``, ``properties``, ``required``,
    ``additionalProperties`` (bool o esquema), ``items`` y ``minItems``/``maxItems``.
    """
    errors: list[str] = []
    declared = schema.get("type")
    if declared is not None:
        names = [str(t) for t in cast(list[Any], declared)] if isinstance(declared, list) else [str(declared)]
        if not any(_is_type(value, n) for n in names):
            return [f"{path}: se esperaba {'|'.join(names)}"]
    if "enum" in schema and value not in cast(list[Any], schema["enum"]):
        errors.append(f"{path}: {short(value)} no está en {short(schema['enum'])}")
    if isinstance(value, dict):
        obj = cast(dict[str, Any], value)
        properties = cast(dict[str, dict[str, Any]], schema.get("properties", {}))
        for name in cast(list[str], schema.get("required", [])):
            if name not in obj:
                errors.append(f"{path}: falta el campo requerido '{name}'")
        extra = schema.get("additionalProperties", True)
        for name, item in obj.items():
            if name in properties:
                errors.extend(validate_schema(item, properties[name], f"{path}.{name}"))
            elif extra is False:
                errors.append(f"{path}: campo no permitido '{name}'")
            elif isinstance(extra, dict):
                errors.extend(validate_schema(item, cast(dict[str, Any], extra), f"{path}.{name}"))
    if isinstance(value, list):
        items = cast(list[Any], value)
        if "minItems" in schema and len(items) < int(schema["minItems"]):
            errors.append(f"{path}: se esperaban al menos {schema['minItems']} elementos")
        if "maxItems" in schema and len(items) > int(schema["maxItems"]):
            errors.append(f"{path}: se esperaban como máximo {schema['maxItems']} elementos")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(items):
                errors.extend(validate_schema(item, cast(dict[str, Any], item_schema), f"{path}[{index}]"))
    return errors


def json_valid(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """La respuesta contiene JSON. Con ``strict: true`` debe ser solo JSON, sin texto ni bloques."""
    if spec.params.get("strict", False):
        try:
            json.loads(run.final_text.strip())
        except ValueError as exc:
            return result(spec, False, f"la respuesta no es solo JSON: {exc}")
        return result(spec, True)
    try:
        extract_json(run.final_text)
    except ValueError as exc:
        return result(spec, False, str(exc))
    return result(spec, True)


def json_schema(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Valida el JSON de la respuesta contra ``params.schema``."""
    schema = spec.params.get("schema")
    if not isinstance(schema, dict):
        return result(spec, False, "falta el parámetro 'schema'")
    try:
        data = extract_json(run.final_text)
    except ValueError as exc:
        return result(spec, False, str(exc))
    errors = validate_schema(data, cast(dict[str, Any], schema))
    return result(spec, not errors, "; ".join(errors[:5]))


def field_equals(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Compara el campo ``path`` del JSON con ``value``.

    Sin ``value``, toma el valor esperado de ``task.expected`` en la misma ruta.
    ``normalize: true`` ignora mayúsculas, tildes y espacios repetidos en los strings.
    """
    path = str(spec.params.get("path", ""))
    if "value" in spec.params:
        expected = spec.params["value"]
    else:
        expected = get_path(task.expected, path)
        if expected is MISSING:
            return result(spec, False, f"sin 'value' y task.expected no tiene la ruta '{path}'")
    try:
        data = extract_json(run.final_text)
    except ValueError as exc:
        return result(spec, False, str(exc))
    actual = get_path(data, path)
    if actual is MISSING:
        return result(spec, False, f"la ruta '{path}' no existe en la respuesta")
    passed = values_equal(actual, expected, normalized=bool(spec.params.get("normalize", False)))
    return result(spec, passed, "" if passed else f"{path}: obtenido {short(actual)}, esperado {short(expected)}")


CHECKS = {"json_valid": json_valid, "json_schema": json_schema, "field_equals": field_equals}

"""Utilidades comunes de los checks: normalización, rutas con puntos y extracción de JSON."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, cast

from arena.evals.models import CheckResult, CheckSpec

MISSING: Any = object()  # centinela: la ruta no existe
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_MAX_DETAIL = 160


def normalize(text: str) -> str:
    """Minúsculas (casefold), sin tildes y con espacios colapsados."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


def normalize_value(value: Any) -> Any:
    """Aplica ``normalize`` a todo string dentro de listas y diccionarios."""
    if isinstance(value, str):
        return normalize(value)
    if isinstance(value, list):
        return [normalize_value(v) for v in cast(list[Any], value)]
    if isinstance(value, dict):
        return {k: normalize_value(v) for k, v in cast(dict[str, Any], value).items()}
    return value


def values_equal(actual: Any, expected: Any, *, normalized: bool) -> bool:
    if normalized:
        return bool(normalize_value(actual) == normalize_value(expected))
    return bool(actual == expected)


def get_path(data: Any, path: str) -> Any:
    """Sigue una ruta con puntos (``a.b.0.c``). Los enteros indexan listas. Devuelve ``MISSING``."""
    current = data
    if not path:
        return current
    for part in path.split("."):
        if isinstance(current, list):
            items = cast(list[Any], current)
            try:
                index = int(part)
            except ValueError:
                return MISSING
            if not -len(items) <= index < len(items):
                return MISSING
            current = items[index]
        elif isinstance(current, dict):
            mapping = cast(dict[str, Any], current)
            if part not in mapping:
                return MISSING
            current = mapping[part]
        else:
            return MISSING
    return current


def extract_json(text: str) -> Any:
    """Extrae el primer JSON de un texto: tolera bloques ```json y texto alrededor.

    Lanza ``ValueError`` si no encuentra ningún objeto o arreglo JSON válido.
    """
    stripped = text.strip()
    candidates = [stripped, *(m.group(1).strip() for m in _FENCE.finditer(text))]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char in "{[":
            try:
                value, _end = decoder.raw_decode(text, index)
            except ValueError:
                continue
            return value
    raise ValueError("no se encontró un objeto o arreglo JSON en la respuesta")


def short(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    return text if len(text) <= _MAX_DETAIL else text[: _MAX_DETAIL - 3] + "..."


def result(spec: CheckSpec, passed: bool, detail: str = "") -> CheckResult:
    return CheckResult(name=spec.label, type=spec.type, passed=passed, detail=detail)


def str_list(value: Any, param: str) -> list[str]:
    """Lee un parámetro que debe ser string o lista de strings."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value:
        return [str(v) for v in cast(list[Any], value)]
    raise ValueError(f"el parámetro '{param}' debe ser un string o una lista no vacía")

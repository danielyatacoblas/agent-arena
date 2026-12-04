"""Checks de agente: estado final del entorno, tools usadas y estado de la corrida."""

from __future__ import annotations

from typing import Any, cast

from arena.evals.models import CheckResult, CheckSpec, EvalTask
from arena.evals.scorers._util import MISSING, get_path, result, short, values_equal
from arena.trace.schema import RunTrace

_MODES = ("equals", "exists", "count", "contains_item")


def _matches(item: Any, fields: dict[str, Any], *, normalized: bool) -> bool:
    if not isinstance(item, dict):
        return False
    obj = cast(dict[str, Any], item)
    return all(k in obj and values_equal(obj[k], v, normalized=normalized) for k, v in fields.items())


def env_state(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Revisa ``run.env_final_state`` en ``path`` (ruta con puntos) con uno de:

    - ``equals``: valor exacto.
    - ``exists``: ``true`` si la ruta debe existir, ``false`` si no.
    - ``count``: largo de la lista; con ``where`` {campo: valor} cuenta solo los que coinciden.
    - ``contains_item``: {campo: valor}; algún elemento de la lista tiene esos campos.

    ``normalize`` (por defecto ``true``) ignora mayúsculas, tildes y espacios en los strings.
    """
    params = spec.params
    modes = [m for m in _MODES if m in params]
    if len(modes) != 1:
        return result(spec, False, f"usa exactamente uno de: {', '.join(_MODES)}")
    mode = modes[0]
    path = str(params.get("path", ""))
    normalized = bool(params.get("normalize", True))
    value = get_path(run.env_final_state, path)
    if mode == "exists":
        exists = value is not MISSING
        passed = exists == bool(params["exists"])
        return result(spec, passed, "" if passed else f"'{path}' {'existe' if exists else 'no existe'}")
    if value is MISSING:
        return result(spec, False, f"la ruta '{path}' no existe en el estado final")
    if mode == "equals":
        passed = values_equal(value, params["equals"], normalized=normalized)
        return result(spec, passed, "" if passed else f"obtenido {short(value)}, esperado {short(params['equals'])}")
    if not isinstance(value, list):
        return result(spec, False, f"'{path}' no es una lista")
    items = cast(list[Any], value)
    if mode == "count":
        where = cast(dict[str, Any], params.get("where") or {})
        count = sum(1 for item in items if _matches(item, where, normalized=normalized)) if where else len(items)
        expected = int(params["count"])
        return result(spec, count == expected, f"{count} elementos (esperado {expected})")
    fields = cast(dict[str, Any], params["contains_item"])
    passed = any(_matches(item, fields, normalized=normalized) for item in items)
    return result(spec, passed, "" if passed else f"ningún elemento con {short(fields)}")


def tool_called(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """La tool ``name`` se llamó al menos ``min`` veces (1 por defecto) y como mucho ``max``.

    ``success_only: true`` cuenta solo las llamadas sin error.
    """
    name = str(spec.params["name"])
    success_only = bool(spec.params.get("success_only", False))
    count = sum(
        1
        for step in run.steps
        for call in step.tool_calls
        if call.tool_name == name and not (success_only and call.is_error)
    )
    low = int(spec.params.get("min", 1))
    high = spec.params.get("max")
    passed = count >= low and (high is None or count <= int(high))
    return result(spec, passed, f"{name}: {count} llamadas (min={low}, max={high})")


def status_ok(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    passed = run.status == "ok"
    return result(spec, passed, "" if passed else f"estado de la corrida: {run.status}")


CHECKS = {"env_state": env_state, "tool_called": tool_called, "status_ok": status_ok}

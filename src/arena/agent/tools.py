"""Tools simuladas: definición, validación de argumentos y ejecución segura."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from arena.providers.base import ToolCall, ToolResult, ToolSpec

Handler = Callable[[dict[str, Any]], Any]

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


class ToolExecutionError(Exception):
    """Error de negocio o fallo inyectado. Se devuelve al modelo como tool_result de error."""


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    handler: Handler


def validate_arguments(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """Validación mínima de JSON Schema (objeto plano): requeridos, tipos y extras."""
    problems: list[str] = []
    properties = cast(dict[str, dict[str, Any]], schema.get("properties", {}))
    for name in cast(list[str], schema.get("required", [])):
        if name not in args:
            problems.append(f"falta el argumento requerido '{name}'")
    for name, value in args.items():
        prop = properties.get(name)
        if prop is None:
            if schema.get("additionalProperties") is False:
                problems.append(f"argumento no permitido '{name}'")
            continue
        expected = _JSON_TYPES.get(str(prop.get("type", "")))
        if expected is None:
            continue
        is_bool = isinstance(value, bool)
        if not isinstance(value, expected) or (is_bool and bool not in expected):
            problems.append(f"'{name}' debe ser {prop.get('type')}")
        elif "enum" in prop and value not in prop["enum"]:
            problems.append(f"'{name}' debe ser uno de {prop['enum']}")
    return problems


def execute_tool(tools: dict[str, Tool], call: ToolCall) -> ToolResult:
    """Ejecuta una tool call. Nunca lanza: todo error vuelve como ``is_error=True``."""

    def error(message: str) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            content=json.dumps({"error": message}, ensure_ascii=False),
            is_error=True,
        )

    if call.parse_error:
        return error(call.parse_error)
    tool = tools.get(call.name)
    if tool is None:
        return error(f"tool desconocida '{call.name}'. Disponibles: {', '.join(sorted(tools))}")
    problems = validate_arguments(tool.spec.parameters, call.arguments)
    if problems:
        return error("; ".join(problems))
    try:
        result = tool.handler(call.arguments)
        content = json.dumps(result, ensure_ascii=False, sort_keys=True)
    except ToolExecutionError as exc:
        return error(str(exc))
    except Exception as exc:  # contrato: nunca lanza; un bug de la tool no tumba la corrida
        return error(f"fallo interno de la tool: {type(exc).__name__}: {exc}")
    return ToolResult(call_id=call.id, name=call.name, content=content)

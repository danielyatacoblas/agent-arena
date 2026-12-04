"""Base de los entornos simulados: estado en memoria y fallos inyectados deterministas."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from arena.agent.tools import Tool, ToolExecutionError

FAULT_MESSAGE = "servicio temporalmente no disponible, intenta de nuevo"


class SimEnv(Protocol):
    name: str

    def tools(self) -> list[Tool]: ...

    def state(self) -> dict[str, Any]: ...


class FaultInjector:
    """Hace fallar la llamada número N (1, 2, ...) de una tool. Mismo guion, mismo fallo."""

    def __init__(self, faults: Mapping[str, Sequence[int]] | None = None) -> None:
        self._faults = {name: set(calls) for name, calls in (faults or {}).items()}
        self.calls: Counter[str] = Counter()

    def check(self, tool_name: str) -> None:
        self.calls[tool_name] += 1
        if self.calls[tool_name] in self._faults.get(tool_name, set()):
            raise ToolExecutionError(FAULT_MESSAGE)


class NullEnv:
    """Entorno sin tools, para tareas de un solo turno (extracción, RAG, instrucciones)."""

    name = "none"

    def tools(self) -> list[Tool]:
        return []

    def state(self) -> dict[str, Any]:
        return {}

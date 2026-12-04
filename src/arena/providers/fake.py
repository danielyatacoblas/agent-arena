"""Proveedor guionado, sin red. Sirve para tests y para probar la CLI gratis.

No es el modo replay (cassettes grabadas, semana 3): aquí las respuestas se
escriben a mano y los tiempos son sintéticos.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Iterable
from dataclasses import dataclass, field

from arena.providers.base import (
    AssistantMessage,
    Clock,
    FinishReason,
    GenerateRequest,
    ProviderError,
    ProviderResponse,
    ToolCall,
    Usage,
    now,
)


@dataclass(frozen=True)
class ScriptedTurn:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=lambda: Usage(tokens_in=100, tokens_out=20))
    finish_reason: FinishReason | None = None
    ttft_s: float = 0.05
    latency_s: float = 0.2
    error: ProviderError | None = None


class ScriptedProvider:
    """Devuelve los turnos del guion en orden y guarda las peticiones recibidas."""

    def __init__(
        self,
        turns: Iterable[ScriptedTurn],
        *,
        name: str = "fake",
        clock: Clock = now,
        realtime: bool = False,
    ) -> None:
        self.name = name
        self._turns = list(turns)
        self._index = 0
        self._clock = clock
        # realtime=True duerme la latencia del guion (para que la demo tenga tiempos creíbles).
        self._realtime = realtime
        self.requests: list[GenerateRequest] = []

    def source_for(self, model: str) -> str:
        return "synthetic"

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        self.requests.append(request)
        if self._index >= len(self._turns):
            raise ProviderError(self.name, "bad_response", "guion agotado")
        turn = self._turns[self._index]
        self._index += 1
        if turn.error is not None:
            raise turn.error
        t_start = self._clock()
        if self._realtime:
            await asyncio.sleep(turn.latency_s)
        finish = turn.finish_reason or ("tool_calls" if turn.tool_calls else "stop")
        return ProviderResponse(
            assistant=AssistantMessage(text=turn.text, tool_calls=turn.tool_calls, provider=self.name),
            usage=turn.usage,
            finish_reason=finish,
            raw_finish_reason=finish,
            t_start=t_start,
            t_first_token=t_start + turn.ttft_s,
            t_end=t_start + turn.latency_s,
            source="synthetic",
        )


def reservas_demo_script() -> list[ScriptedTurn]:
    """Guion que resuelve la tarea smoke ``reservas-001`` (incluye un reintento tras el fallo inyectado)."""
    ids = (f"call_{i}" for i in itertools.count())
    return [
        ScriptedTurn(
            tool_calls=(ToolCall(next(ids), "buscar_disponibilidad", {"fecha": "2026-12-12", "personas": 4}),),
        ),
        ScriptedTurn(
            tool_calls=(
                ToolCall(
                    next(ids),
                    "crear_reserva",
                    {"nombre": "Ana Torres", "fecha": "2026-12-12", "hora": "20:00", "personas": 4},
                ),
            ),
        ),
        ScriptedTurn(
            text="El sistema falló. Reintento.",
            tool_calls=(
                ToolCall(
                    next(ids),
                    "crear_reserva",
                    {"nombre": "Ana Torres", "fecha": "2026-12-12", "hora": "20:00", "personas": 4},
                ),
            ),
        ),
        ScriptedTurn(text="Listo: reserva R-0001 para 4 personas el 2026-12-12 a las 20:00."),
    ]

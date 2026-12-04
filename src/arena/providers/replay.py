"""Cassettes: grabar respuestas de un proveedor y reproducirlas sin red, con sus tiempos.

Se graba en el nivel neutral (texto, tool calls, usage, tiempos relativos y ``source``),
nunca la petición HTTP: no hay cabeceras ni claves que limpiar. La clave es el
``request_hash`` de la petición neutral, que no incluye la parte nativa, así que el
replay reconstruye la misma conversación y encuentra la siguiente respuesta.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from arena.providers.base import (
    AssistantMessage,
    Clock,
    FinishReason,
    GenerateRequest,
    Provider,
    ProviderError,
    ProviderResponse,
    ToolCall,
    Usage,
    now,
    request_hash,
)

CASSETTE_VERSION = 1


class RecordedCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None


class RecordedResponse(BaseModel):
    provider: str
    model: str
    source: str
    text: str
    tool_calls: list[RecordedCall] = Field(default_factory=list[RecordedCall])
    tokens_in: int
    cache_read: int
    cache_write: int
    tokens_out: int
    tokens_reasoning: int | None
    usage_reported: bool = True
    finish_reason: str
    raw_finish_reason: str | None
    ttft_s: float | None
    latency_s: float


class Cassette(BaseModel):
    version: int = CASSETTE_VERSION
    entries: dict[str, list[RecordedResponse]] = Field(default_factory=dict[str, list[RecordedResponse]])
    # Cuántas respuestas de cada clave ya se reprodujeron. Lo comparten todos los
    # ReplayProvider creados con este mismo objeto (candidatos y jueces), como en la grabación.
    _consumed: dict[str, int] = PrivateAttr(default_factory=dict[str, int])

    def next_response(self, key: str) -> RecordedResponse | None:
        items = self.entries.get(key, [])
        index = self._consumed.get(key, 0)
        if index >= len(items):
            return None
        self._consumed[key] = index + 1
        return items[index]

    def provider_names(self) -> list[str]:
        return sorted({r.provider for items in self.entries.values() for r in items})

    @classmethod
    def load(cls, path: str | Path) -> Cassette:
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.model_validate_json(p.read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump(mode="json")
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def provider_for_model(self, model: str) -> str | None:
        """Nombre de proveedor con el que se grabó ``model`` (forma parte del hash de petición)."""
        return next((r.provider for items in self.entries.values() for r in items if r.model == model), None)

    def add(self, key: str, response: RecordedResponse) -> None:
        self.entries.setdefault(key, []).append(response)


def record_response(response: ProviderResponse, provider: str, model: str) -> RecordedResponse:
    u = response.usage
    return RecordedResponse(
        provider=provider,
        model=model,
        source=response.source,
        text=response.assistant.text,
        tool_calls=[
            RecordedCall(id=c.id, name=c.name, arguments=c.arguments, parse_error=c.parse_error)
            for c in response.assistant.tool_calls
        ],
        tokens_in=u.tokens_in,
        cache_read=u.cache_read,
        cache_write=u.cache_write,
        tokens_out=u.tokens_out,
        tokens_reasoning=u.tokens_reasoning,
        usage_reported=u.reported,
        finish_reason=response.finish_reason,
        raw_finish_reason=response.raw_finish_reason,
        ttft_s=None if response.t_first_token is None else response.t_first_token - response.t_start,
        latency_s=response.t_end - response.t_start,
    )


class RecordingProvider:
    """Envuelve un proveedor real y guarda cada respuesta en el cassette (en memoria; llamar ``save``)."""

    def __init__(self, inner: Provider, cassette: Cassette) -> None:
        self.inner = inner
        self.name = inner.name
        self.cassette = cassette

    def source_for(self, model: str) -> str:
        return self.inner.source_for(model)

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        response = await self.inner.generate(request)
        self.cassette.add(request_hash(self.name, request), record_response(response, self.name, request.model))
        return response


class ReplayProvider:
    """Reproduce un cassette. Misma petición, misma respuesta, sin red ni costo.

    Con ``realtime=True`` duerme la latencia grabada (``speed`` la acelera) para que la
    UI muestre el streaming con tiempos reales. Los tiempos de la traza son los grabados.
    """

    def __init__(
        self,
        cassette: Cassette,
        provider_name: str,
        *,
        clock: Clock = now,
        realtime: bool = False,
        speed: float = 1.0,
    ) -> None:
        self.name = provider_name
        self._clock = clock
        self._realtime = realtime
        self._speed = speed
        self._cassette = cassette
        # Un mismo modelo puede grabarse bajo varios nombres de proveedor (p. ej. candidato y
        # juez sintéticos). El hash incluye el nombre: se prueba primero el propio y luego el resto.
        self._names = [provider_name, *(n for n in cassette.provider_names() if n != provider_name)]
        self._sources: dict[str, str] = {}
        for name in self._names:
            for items in cassette.entries.values():
                for r in items:
                    if r.provider == name:
                        self._sources.setdefault(r.model, r.source)

    def source_for(self, model: str) -> str:
        return self._sources.get(model, "synthetic")

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        rec: RecordedResponse | None = None
        for name in self._names:
            rec = self._cassette.next_response(request_hash(name, request))
            if rec is not None:
                break
        if rec is None:
            key = request_hash(self.name, request)
            raise ProviderError(self.name, "bad_request", f"petición no grabada en el cassette ({key[:19]}…)")
        t_start = self._clock()
        if self._realtime:
            await asyncio.sleep(rec.latency_s / self._speed)
        finish: FinishReason = rec.finish_reason  # type: ignore[assignment]
        return ProviderResponse(
            assistant=AssistantMessage(
                text=rec.text,
                tool_calls=tuple(ToolCall(c.id, c.name, c.arguments, c.parse_error) for c in rec.tool_calls),
                provider=self.name,
            ),
            usage=Usage(
                tokens_in=rec.tokens_in,
                cache_read=rec.cache_read,
                cache_write=rec.cache_write,
                tokens_out=rec.tokens_out,
                tokens_reasoning=rec.tokens_reasoning,
                reported=rec.usage_reported,
            ),
            finish_reason=finish,
            raw_finish_reason=rec.raw_finish_reason,
            t_start=t_start,
            t_first_token=None if rec.ttft_s is None else t_start + rec.ttft_s,
            t_end=t_start + rec.latency_s,
            source=rec.source,
            replayed=True,
        )

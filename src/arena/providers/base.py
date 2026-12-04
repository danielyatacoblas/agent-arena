"""Tipos neutrales compartidos por todos los adaptadores de proveedor.

La capa es propia (no LiteLLM): cada adaptador traduce estos tipos al formato
nativo de su SDK y normaliza la respuesta (tokens por tipo, tiempos, tool calls).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

FinishReason = Literal["stop", "tool_calls", "length", "refusal", "content_filter", "error", "other"]
ErrorKind = Literal["rate_limit", "auth", "bad_request", "server", "network", "bad_response"]

Clock = Callable[[], float]

_ANCHOR_WALL = time.time()
_ANCHOR_PERF = time.perf_counter()


def now() -> float:
    """Segundos desde epoch con la resolución de perf_counter (estable para TTFT)."""
    return _ANCHOR_WALL + (time.perf_counter() - _ANCHOR_PERF)


@dataclass(frozen=True)
class ToolSpec:
    """Definición de una tool en JSON Schema, igual para los tres proveedores."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Si el modelo mandó argumentos que no son JSON válido, se guarda el error y
    # el bucle de agente devuelve un tool_result de error en vez de ejecutar.
    parse_error: str | None = None


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    # Proveedor que generó el mensaje y su forma nativa. Se reenvía tal cual en el
    # siguiente turno: Claude exige devolver los bloques thinking con su firma y
    # Gemini 3 exige devolver las thought signatures de cada function call.
    provider: str | None = None
    native: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolResultsMessage:
    results: tuple[ToolResult, ...]


Message = UserMessage | AssistantMessage | ToolResultsMessage


@dataclass(frozen=True)
class Usage:
    """Tokens normalizados.

    - ``tokens_in``: entrada SIN caché (ojo: ``gen_ai.usage.input_tokens`` de OTel sí
      incluye caché; ``usage.input_tokens`` de Claude no).
    - ``cache_read`` / ``cache_write``: tokens de entrada leídos o escritos en caché.
    - ``tokens_out``: toda la salida facturada, razonamiento incluido.
    - ``tokens_reasoning``: parte de ``tokens_out`` que es razonamiento, o ``None``
      si el proveedor no la separa (Claude no la separa).
    """

    tokens_in: int = 0
    cache_read: int = 0
    cache_write: int = 0
    tokens_out: int = 0
    tokens_reasoning: int | None = None
    # False si el proveedor no mandó usage (stream cortado, endpoint que lo ignora):
    # el costo queda como desconocido en vez de un 0 engañoso.
    reported: bool = True

    @property
    def prompt_total(self) -> int:
        return self.tokens_in + self.cache_read + self.cache_write


@dataclass(frozen=True)
class GenerateRequest:
    model: str
    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    max_tokens: int = 4096


@dataclass(frozen=True)
class ProviderResponse:
    assistant: AssistantMessage
    usage: Usage
    finish_reason: FinishReason
    raw_finish_reason: str | None
    t_start: float
    # Primer delta de contenido de cualquier tipo (texto o tool call) en streaming.
    # No cuenta razonamiento: los modelos que piensan tardan más en el primero.
    t_first_token: float | None
    t_end: float
    # Origen honesto de la salida: "ollama:<modelo>", "synthetic" o "live:<proveedor>:<modelo>".
    # En replay se conserva el origen de la grabación.
    source: str = "synthetic"
    # True si la respuesta salió de un cassette (no de una llamada nueva).
    replayed: bool = False


def live_source(provider: str, model: str) -> str:
    return f"live:{provider}:{model}"


class Provider(Protocol):
    name: str

    def source_for(self, model: str) -> str:
        """Origen que tendrán las respuestas de ``model`` (ver ``ProviderResponse.source``)."""
        ...

    async def generate(self, request: GenerateRequest) -> ProviderResponse: ...


class ProviderError(Exception):
    def __init__(
        self,
        provider: str,
        kind: ErrorKind,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(f"[{provider}] {kind}: {message}")
        self.provider = provider
        self.kind: ErrorKind = kind
        self.retryable = retryable
        self.status_code = status_code


def _message_to_canonical(message: Message) -> dict[str, Any]:
    if isinstance(message, UserMessage):
        return {"role": "user", "text": message.text}
    if isinstance(message, AssistantMessage):
        return {
            "role": "assistant",
            "text": message.text,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in message.tool_calls],
        }
    return {
        "role": "tool",
        "results": [
            {"call_id": r.call_id, "name": r.name, "content": r.content, "is_error": r.is_error}
            for r in message.results
        ],
    }


def sha256_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(data.encode("utf-8")).hexdigest()


def request_hash(provider: str, request: GenerateRequest) -> str:
    """Hash estable de la petición neutral (sin la parte nativa), para replay y dedupe."""
    return sha256_json(
        {
            "provider": provider,
            "model": request.model,
            "system": request.system,
            "max_tokens": request.max_tokens,
            "tools": [
                {"name": t.name, "description": t.description, "parameters": t.parameters} for t in request.tools
            ],
            "messages": [_message_to_canonical(m) for m in request.messages],
        }
    )


def parse_tool_arguments(raw: str | None) -> tuple[dict[str, Any], str | None]:
    """Parsea argumentos JSON de una tool call. Nunca lanza: devuelve el error."""
    if raw is None or raw.strip() == "":
        return {}, None
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"argumentos no son JSON válido: {exc.msg}"
    if not isinstance(value, dict):
        return {}, "argumentos no son un objeto JSON"
    return dict(value), None  # pyright: ignore[reportUnknownArgumentType]

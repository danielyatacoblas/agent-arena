"""Adaptador de Ollama local (API nativa ``/api/chat`` en streaming NDJSON). Gratis, sin claves.

Convención de ids en Arena: ``ollama/<modelo>`` (p. ej. ``ollama/qwen3:4b``). El
prefijo se quita al llamar a la API. ``source`` = ``ollama:<modelo>``.

Variantes de configuración del mismo modelo, como candidatos distintos del leaderboard:
``ollama/qwen3:4b?temperature=0.7&think=false&label=ace``. ``label`` solo nombra la
variante (p. ej. "con reglas ACE"); no se envía a la API.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import parse_qs

import httpx

from arena.providers.base import (
    AssistantMessage,
    Clock,
    FinishReason,
    GenerateRequest,
    Message,
    ProviderError,
    ProviderResponse,
    ToolCall,
    Usage,
    UserMessage,
    now,
)
from arena.providers.retry import with_retries

PROVIDER = "ollama"
PREFIX = "ollama/"
DEFAULT_HOST = "http://127.0.0.1:11434"


OPTION_KEYS = {"temperature": float, "top_p": float, "seed": int, "num_ctx": int}
VARIANT_KEYS = {*OPTION_KEYS, "think", "label"}


@dataclass(frozen=True)
class Variant:
    name: str  # nombre del modelo en Ollama, sin prefijo ni parámetros
    options: dict[str, float | int]
    think: bool | None
    label: str | None


def parse_variant(model: str) -> Variant:
    base, _, query = model.removeprefix(PREFIX).partition("?")
    options: dict[str, float | int] = {}
    think: bool | None = None
    label: str | None = None
    for key, values in parse_qs(query, keep_blank_values=True).items():
        if key not in VARIANT_KEYS:
            raise ValueError(f"parámetro de variante desconocido '{key}'. Válidos: {', '.join(sorted(VARIANT_KEYS))}")
        value = values[-1]
        if key == "think":
            if value not in ("true", "false"):
                raise ValueError("think debe ser true o false")
            think = value == "true"
        elif key == "label":
            label = value
        else:
            options[key] = OPTION_KEYS[key](value)
    return Variant(name=base, options=options, think=think, label=label)


def is_ollama_model(model: str) -> bool:
    return model.startswith(PREFIX)


def ollama_name(model: str) -> str:
    return parse_variant(model).name


def ollama_source(model: str) -> str:
    return f"ollama:{ollama_name(model)}"


def to_native_messages(system: str, messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    native: list[dict[str, Any]] = []
    if system:
        native.append({"role": "system", "content": system})
    for message in messages:
        if isinstance(message, UserMessage):
            native.append({"role": "user", "content": message.text})
        elif isinstance(message, AssistantMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": message.text}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in message.tool_calls
                ]
            native.append(entry)
        else:
            native.extend({"role": "tool", "content": r.content, "tool_name": r.name} for r in message.results)
    return native


class OllamaProvider:
    name = PROVIDER

    def __init__(
        self,
        *,
        host: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        clock: Clock = now,
        attempts: int = 2,
        retry_delay: float = 1.0,
        timeout: float = 600.0,
    ) -> None:
        self._url = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/") + "/api/chat"
        if not self._url.startswith("http"):
            self._url = "http://" + self._url
        self._http = http_client or httpx.AsyncClient(timeout=timeout)
        self._clock = clock
        self._attempts = attempts
        self._retry_delay = retry_delay

    def source_for(self, model: str) -> str:
        return ollama_source(model)

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        variant = parse_variant(request.model)
        body: dict[str, Any] = {
            "model": variant.name,
            "messages": to_native_messages(request.system, request.messages),
            "stream": True,
            "options": {"num_predict": request.max_tokens, **variant.options},
        }
        if variant.think is not None:
            body["think"] = variant.think
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        return body

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        return await with_retries(
            lambda: self._generate_once(request), attempts=self._attempts, base_delay=self._retry_delay
        )

    async def _generate_once(self, request: GenerateRequest) -> ProviderResponse:
        body = self.build_body(request)
        t_start = self._clock()
        t_first: float | None = None
        text: list[str] = []
        calls: list[ToolCall] = []
        final: dict[str, Any] | None = None
        try:
            async with self._http.stream("POST", self._url, json=body) as resp:
                if resp.status_code != 200:
                    raw = (await resp.aread()).decode("utf-8", "replace")[:500]
                    kind = "server" if resp.status_code >= 500 else "bad_request"
                    raise ProviderError(PROVIDER, kind, raw, retryable=kind == "server", status_code=resp.status_code)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = _load(line)
                    if "error" in chunk:
                        raise ProviderError(PROVIDER, "bad_response", str(chunk["error"])[:500])
                    message = cast(dict[str, Any], chunk.get("message") or {})
                    content = message.get("content")
                    if content:
                        if t_first is None:
                            t_first = self._clock()
                        text.append(str(content))
                    for tc in cast(list[dict[str, Any]], message.get("tool_calls") or []):
                        if t_first is None:
                            t_first = self._clock()
                        fn = cast(dict[str, Any], tc.get("function") or {})
                        args = fn.get("arguments")
                        call_id = str(tc.get("id") or f"call_{len(calls)}")
                        if isinstance(args, dict):
                            arguments = dict(cast(dict[str, Any], args))
                            calls.append(ToolCall(call_id, str(fn.get("name", "")), arguments))
                        else:
                            calls.append(
                                ToolCall(
                                    call_id,
                                    str(fn.get("name", "")),
                                    {},
                                    parse_error="argumentos no son un objeto JSON",
                                )
                            )
                    if chunk.get("done"):
                        final = chunk
                        break
        except ProviderError:
            raise
        except httpx.ConnectError as exc:
            raise ProviderError(
                PROVIDER, "network", f"Ollama no responde en {self._url}: ¿está corriendo? ({exc})"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(PROVIDER, "network", str(exc), retryable=True) from exc
        t_end = self._clock()

        raw_finish = None if final is None else str(final.get("done_reason") or "stop")
        finish: FinishReason
        if raw_finish == "length":
            finish = "length"
        elif raw_finish is None:
            finish = "other"
        else:
            finish = "tool_calls" if calls else "stop"
        usage = (
            Usage(reported=False)
            if final is None
            else Usage(
                tokens_in=int(final.get("prompt_eval_count") or 0),
                tokens_out=int(final.get("eval_count") or 0),
                tokens_reasoning=None,  # Ollama cuenta el "thinking" dentro de eval_count
            )
        )
        return ProviderResponse(
            assistant=AssistantMessage(text="".join(text), tool_calls=tuple(calls), provider=PROVIDER),
            usage=usage,
            finish_reason=finish,
            raw_finish_reason=raw_finish,
            t_start=t_start,
            t_first_token=t_first,
            t_end=t_end,
            source=ollama_source(request.model),
        )


def _load(line: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ProviderError(PROVIDER, "bad_response", f"línea NDJSON no es JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ProviderError(PROVIDER, "bad_response", "línea NDJSON no es un objeto")
    return cast(dict[str, Any], value)

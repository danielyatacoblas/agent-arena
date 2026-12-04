"""Adaptador de DeepSeek en Vertex AI MaaS (API compatible con Chat Completions).

Nunca usa la API hospedada de DeepSeek: solo el endpoint de Vertex con
credenciales ADC de Google Cloud. Endpoint y id de modelo confirmados el
2026-12-03 en:
- https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/deepseek
- https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/maas/call-open-model-apis.md.txt

``stream_options.include_usage`` no aparece en esa documentación (el ejemplo de
streaming trae ``usage`` en el último fragmento igual). Se envía por defecto y se
puede apagar con ``include_usage=False`` si el endpoint lo rechaza.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, cast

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
    live_source,
    now,
    parse_tool_arguments,
)
from arena.providers.retry import with_retries

PROVIDER = "deepseek-vertex"
SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)

TokenProvider = Callable[[], Awaitable[str]]

_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "tool_calls": "tool_calls",
    "length": "length",
    "content_filter": "content_filter",
}


def endpoint_url(project: str, location: str = "global") -> str:
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions"


class AdcTokenProvider:
    """Token OAuth de Application Default Credentials, con caché hasta 5 min antes de expirar."""

    def __init__(self) -> None:
        self._credentials: Any = None
        self._lock = asyncio.Lock()

    async def __call__(self) -> str:
        async with self._lock:
            return await asyncio.to_thread(self._token_sync)

    def _token_sync(self) -> str:
        import google.auth
        import google.auth.transport.requests

        if self._credentials is None:
            found: Any = google.auth.default(scopes=list(SCOPES))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            self._credentials = found[0]
        creds: Any = self._credentials
        expiry: dt.datetime | None = getattr(creds, "expiry", None)
        if expiry is not None and expiry.tzinfo is None:
            # google-auth guarda expiry como UTC "naive": sin esto, .timestamp() lo lee como hora local.
            expiry = expiry.replace(tzinfo=dt.UTC)
        fresh = bool(creds.token) and expiry is not None and expiry.timestamp() - time.time() > 300
        if not fresh:
            creds.refresh(google.auth.transport.requests.Request())
        return str(creds.token)


def to_native_messages(
    system: str, messages: tuple[Message, ...], *, send_reasoning_back: bool = False
) -> list[dict[str, Any]]:
    native: list[dict[str, Any]] = []
    if system:
        native.append({"role": "system", "content": system})
    for message in messages:
        if isinstance(message, UserMessage):
            native.append({"role": "user", "content": message.text})
        elif isinstance(message, AssistantMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": message.text or None}
            native_reasoning = _native_reasoning(message)
            if send_reasoning_back and native_reasoning:
                entry["reasoning_content"] = native_reasoning
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": json.dumps(c.arguments, ensure_ascii=False),
                        },
                    }
                    for c in message.tool_calls
                ]
            native.append(entry)
        else:
            native.extend({"role": "tool", "tool_call_id": r.call_id, "content": r.content} for r in message.results)
    return native


def _native_reasoning(message: AssistantMessage) -> str | None:
    native = cast(object, message.native)
    if message.provider != PROVIDER or not isinstance(native, dict):
        return None
    value = cast(dict[str, Any], native).get("reasoning_content")
    return value if isinstance(value, str) else None


@dataclass
class _PendingCall:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list[str])


def _status_error(status: int, body: str) -> ProviderError:
    detail = body[:500]
    if status == 429:
        return ProviderError(PROVIDER, "rate_limit", detail, retryable=True, status_code=status)
    if status in (401, 403):
        return ProviderError(PROVIDER, "auth", detail, status_code=status)
    if status >= 500:
        return ProviderError(PROVIDER, "server", detail, retryable=True, status_code=status)
    return ProviderError(PROVIDER, "bad_request", detail, status_code=status)


class DeepSeekVertexProvider:
    name = PROVIDER

    def __init__(
        self,
        *,
        project: str,
        location: str = "global",
        http_client: httpx.AsyncClient | None = None,
        token_provider: TokenProvider | None = None,
        clock: Clock = now,
        attempts: int = 3,
        retry_delay: float = 1.0,
        include_usage: bool = True,
        send_reasoning_back: bool = False,
        timeout: float = 120.0,
    ) -> None:
        self._url = endpoint_url(project, location)
        self._http = http_client or httpx.AsyncClient(timeout=timeout)
        self._token = token_provider or AdcTokenProvider()
        self._clock = clock
        self._attempts = attempts
        self._retry_delay = retry_delay
        self._include_usage = include_usage
        # DeepSeek en modo razonamiento con tools pide reenviar reasoning_content dentro del
        # mismo turno. Sin verificar si Vertex MaaS lo exige o lo acepta: apagado por defecto.
        self._send_reasoning_back = send_reasoning_back

    def build_body(self, request: GenerateRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": to_native_messages(
                request.system, request.messages, send_reasoning_back=self._send_reasoning_back
            ),
            "max_tokens": request.max_tokens,
            "stream": True,
        }
        if self._include_usage:
            body["stream_options"] = {"include_usage": True}
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
        return body

    def source_for(self, model: str) -> str:
        return live_source(PROVIDER, model)

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        return await with_retries(
            lambda: self._generate_once(request), attempts=self._attempts, base_delay=self._retry_delay
        )

    async def _generate_once(self, request: GenerateRequest) -> ProviderResponse:
        body = self.build_body(request)
        try:
            token = await self._token()
        except Exception as exc:
            raise ProviderError(PROVIDER, "auth", f"sin credenciales ADC: {exc}") from exc
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

        t_start = self._clock()
        t_first: float | None = None
        text: list[str] = []
        reasoning: list[str] = []
        seen_chunk = False
        pending: dict[int, _PendingCall] = {}
        raw_finish: str | None = None
        usage_raw: dict[str, Any] | None = None
        try:
            async with self._http.stream("POST", self._url, json=body, headers=headers) as resp:
                if resp.status_code != 200:
                    raw = (await resp.aread()).decode("utf-8", "replace")
                    raise _status_error(resp.status_code, raw)
                async for line in resp.aiter_lines():
                    data = _sse_data(line)
                    if data is None:
                        continue
                    if data == "[DONE]":
                        break
                    seen_chunk = True
                    chunk = _load_chunk(data)
                    if "error" in chunk:
                        raise ProviderError(PROVIDER, "bad_response", json.dumps(chunk["error"])[:500])
                    if isinstance(chunk.get("usage"), dict):
                        usage_raw = cast(dict[str, Any], chunk["usage"])
                    choices = cast(list[dict[str, Any]], chunk.get("choices") or [])
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        raw_finish = str(choice["finish_reason"])
                    delta = cast(dict[str, Any], choice.get("delta") or {})
                    if delta.get("reasoning_content"):
                        reasoning.append(str(delta["reasoning_content"]))
                    content = delta.get("content")
                    if content:
                        if t_first is None:
                            t_first = self._clock()
                        text.append(str(content))
                    for tc in cast(list[dict[str, Any]], delta.get("tool_calls") or []):
                        if t_first is None:
                            t_first = self._clock()
                        slot = pending.setdefault(int(tc.get("index", len(pending))), _PendingCall())
                        if tc.get("id"):
                            slot.id = str(tc["id"])
                        fn = cast(dict[str, Any], tc.get("function") or {})
                        if fn.get("name"):
                            slot.name += str(fn["name"])
                        if fn.get("arguments"):
                            slot.arguments.append(str(fn["arguments"]))
        except Exception as exc:
            error = _map_exception(exc)
            if seen_chunk:
                # Ya hubo salida (y tokens cobrados): reintentar duplicaría costo y rompería el TTFT.
                error.retryable = False
            raise error from exc
        t_end = self._clock()

        calls: list[ToolCall] = []
        for index in sorted(pending):
            slot = pending[index]
            arguments, error = parse_tool_arguments("".join(slot.arguments))
            calls.append(
                ToolCall(
                    id=slot.id or f"call_{index}",
                    name=slot.name,
                    arguments=arguments,
                    parse_error=error,
                )
            )
        finish = _FINISH.get(raw_finish or "", "other")
        if calls and finish == "stop":
            finish = "tool_calls"
        return ProviderResponse(
            assistant=AssistantMessage(
                text="".join(text),
                tool_calls=tuple(calls),
                provider=PROVIDER,
                native={"reasoning_content": "".join(reasoning)} if reasoning else None,
            ),
            usage=_usage(usage_raw),
            finish_reason=finish,
            raw_finish_reason=raw_finish,
            t_start=t_start,
            t_first_token=t_first,
            t_end=t_end,
            source=live_source(PROVIDER, request.model),
        )


def _map_exception(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TransportError):
        return ProviderError(PROVIDER, "network", str(exc), retryable=True)
    if isinstance(exc, httpx.HTTPError):
        return ProviderError(PROVIDER, "bad_response", f"{type(exc).__name__}: {exc}")
    if isinstance(exc, ValueError | TypeError | AttributeError | KeyError):
        return ProviderError(PROVIDER, "bad_response", f"fragmento con forma inesperada: {type(exc).__name__}: {exc}")
    raise exc


def _sse_data(line: str) -> str | None:
    if not line.startswith("data:"):
        return None
    return line[5:].strip()


def _load_chunk(data: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ProviderError(PROVIDER, "bad_response", f"fragmento SSE no es JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ProviderError(PROVIDER, "bad_response", "fragmento SSE no es un objeto")
    return cast(dict[str, Any], value)


def _int(value: Any) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _usage(raw: dict[str, Any] | None) -> Usage:
    if raw is None:
        return Usage(reported=False)
    prompt = _int(raw.get("prompt_tokens"))
    prompt_details = cast(dict[str, Any], raw.get("prompt_tokens_details") or {})
    cached = _int(prompt_details.get("cached_tokens")) or _int(raw.get("prompt_cache_hit_tokens"))
    completion_details = cast(dict[str, Any], raw.get("completion_tokens_details") or {})
    reasoning = completion_details.get("reasoning_tokens")
    return Usage(
        tokens_in=max(prompt - cached, 0),
        cache_read=cached,
        cache_write=0,
        tokens_out=_int(raw.get("completion_tokens")),
        tokens_reasoning=None if reasoning is None else _int(reasoning),
    )

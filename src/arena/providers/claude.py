"""Adaptador de Claude (API directa de Anthropic, SDK oficial ``anthropic``).

Credenciales: las resuelve el SDK (``ANTHROPIC_API_KEY`` o el perfil de
``ant auth login``). Nunca se leen ni se guardan aquí.
"""

from __future__ import annotations

from typing import Any, cast

import anthropic
from anthropic import AsyncAnthropic

from arena.providers.base import (
    AssistantMessage,
    Clock,
    FinishReason,
    GenerateRequest,
    Message,
    ProviderError,
    ProviderResponse,
    ToolCall,
    ToolResultsMessage,
    Usage,
    UserMessage,
    live_source,
    now,
)

PROVIDER = "claude"

_FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "refusal",
}


def to_native_messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    native: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, UserMessage):
            native.append({"role": "user", "content": message.text})
        elif isinstance(message, AssistantMessage):
            if message.provider == PROVIDER and message.native is not None:
                # Bloques tal cual (thinking con firma incluido): la API exige no editarlos.
                native.append({"role": "assistant", "content": message.native})
                continue
            blocks: list[dict[str, Any]] = []
            if message.text:
                blocks.append({"type": "text", "text": message.text})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in message.tool_calls
            )
            native.append({"role": "assistant", "content": blocks})
        else:
            native.append(_tool_results(message))
    return native


def _tool_results(message: ToolResultsMessage) -> dict[str, Any]:
    # Todos los resultados en UN solo mensaje de usuario (si se separan, Claude
    # aprende a no hacer llamadas en paralelo).
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": r.call_id,
                "content": r.content,
                "is_error": r.is_error,
            }
            for r in message.results
        ],
    }


def _is_first_content(event: Any) -> bool:
    kind = getattr(event, "type", None)
    if kind == "content_block_delta":
        return getattr(event.delta, "type", None) in ("text_delta", "input_json_delta")
    if kind == "content_block_start":
        return getattr(event.content_block, "type", None) == "tool_use"
    return False


def _stream_error_type(body: object) -> str | None:
    if isinstance(body, dict):
        error = cast(dict[str, Any], body).get("error")
        if isinstance(error, dict):
            kind = cast(dict[str, Any], error).get("type")
            return kind if isinstance(kind, str) else None
    return None


def _map_error(exc: anthropic.AnthropicError) -> ProviderError:
    if isinstance(exc, anthropic.RateLimitError):
        return ProviderError(PROVIDER, "rate_limit", str(exc), retryable=True, status_code=429)
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return ProviderError(PROVIDER, "auth", str(exc), status_code=exc.status_code)
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code < 400:
            # Error dentro del stream (HTTP 200), p. ej. overloaded_error: se clasifica por su tipo.
            kind = _stream_error_type(exc.body)
            if kind in ("overloaded_error", "api_error"):
                return ProviderError(PROVIDER, "server", str(exc), retryable=True, status_code=529)
            if kind == "rate_limit_error":
                return ProviderError(PROVIDER, "rate_limit", str(exc), retryable=True, status_code=429)
            return ProviderError(PROVIDER, "bad_response", str(exc), status_code=exc.status_code)
        if exc.status_code >= 500:
            return ProviderError(PROVIDER, "server", str(exc), retryable=True, status_code=exc.status_code)
        return ProviderError(PROVIDER, "bad_request", str(exc), status_code=exc.status_code)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError(PROVIDER, "network", str(exc), retryable=True)
    return ProviderError(PROVIDER, "bad_response", str(exc))


class ClaudeProvider:
    name = PROVIDER

    def __init__(
        self,
        client: AsyncAnthropic | None = None,
        *,
        clock: Clock = now,
        max_retries: int = 2,
    ) -> None:
        # El SDK ya reintenta 429/5xx/red con backoff (max_retries).
        self._client = client or AsyncAnthropic(max_retries=max_retries)
        self._clock = clock

    def build_params(self, request: GenerateRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": to_native_messages(request.messages),
        }
        if request.system:
            params["system"] = request.system
        if request.tools:
            params["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                    # Los argumentos llegan en streaming: el TTFT de una tool call es
                    # comparable con el de Gemini/DeepSeek. El bucle valida el input.
                    "eager_input_streaming": True,
                }
                for t in request.tools
            ]
        return params

    def source_for(self, model: str) -> str:
        return live_source(PROVIDER, model)

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        params = self.build_params(request)
        t_start = self._clock()
        t_first: float | None = None
        try:
            async with self._client.messages.stream(**cast(Any, params)) as stream:
                async for event in stream:
                    if t_first is None and _is_first_content(event):
                        t_first = self._clock()
                final = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _map_error(exc) from exc
        except ValueError as exc:
            # Con eager_input_streaming, un JSON de tool inválido puede llegar como ValueError.
            raise ProviderError(PROVIDER, "bad_response", f"respuesta inválida: {exc}") from exc
        t_end = self._clock()

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in final.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                raw_input: Any = block.input
                if isinstance(raw_input, dict):
                    calls.append(
                        ToolCall(
                            id=block.id,
                            name=block.name,
                            arguments=dict(cast(dict[str, Any], raw_input)),
                        )
                    )
                else:
                    calls.append(
                        ToolCall(
                            id=block.id,
                            name=block.name,
                            arguments={},
                            parse_error="input de la tool no es un objeto JSON",
                        )
                    )

        native = [block.model_dump(mode="json", exclude_none=True) for block in final.content]
        u = final.usage
        usage = Usage(
            tokens_in=u.input_tokens,
            cache_read=u.cache_read_input_tokens or 0,
            cache_write=u.cache_creation_input_tokens or 0,
            tokens_out=u.output_tokens,
            tokens_reasoning=None,  # Claude cuenta el razonamiento dentro de output_tokens.
        )
        raw_finish = final.stop_reason
        finish: FinishReason = _FINISH.get(raw_finish or "", "other")
        return ProviderResponse(
            assistant=AssistantMessage(
                text="".join(text_parts),
                tool_calls=tuple(calls),
                provider=PROVIDER,
                native=native,
            ),
            usage=usage,
            finish_reason=finish,
            raw_finish_reason=raw_finish,
            t_start=t_start,
            t_first_token=t_first,
            t_end=t_end,
            source=live_source(PROVIDER, request.model),
        )

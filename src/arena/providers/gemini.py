"""Adaptador de Gemini en Vertex AI (SDK ``google-genai``).

Credenciales: Application Default Credentials de Google Cloud
(``gcloud auth application-default login`` o cuenta de servicio). Proyecto en
``ARENA_GCP_PROJECT`` o ``GOOGLE_CLOUD_PROJECT``.
"""

from __future__ import annotations

import uuid

import httpx
from google import genai
from google.auth import exceptions as auth_exceptions
from google.genai import errors as genai_errors
from google.genai import types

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
)
from arena.providers.retry import with_retries

PROVIDER = "gemini"

_CONTENT_FILTER = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "MODEL_ARMOR",
}


def to_native_contents(messages: tuple[Message, ...]) -> list[types.Content]:
    contents: list[types.Content] = []
    for message in messages:
        if isinstance(message, UserMessage):
            contents.append(types.Content(role="user", parts=[types.Part(text=message.text)]))
        elif isinstance(message, AssistantMessage):
            if message.provider == PROVIDER and isinstance(message.native, types.Content):
                # Se reenvía tal cual: Gemini 3 exige las thought signatures de cada part.
                contents.append(message.native)
                continue
            parts: list[types.Part] = []
            if message.text:
                parts.append(types.Part(text=message.text))
            parts.extend(
                types.Part(function_call=types.FunctionCall(id=_wire_id(c.id), name=c.name, args=c.arguments))
                for c in message.tool_calls
            )
            contents.append(types.Content(role="model", parts=parts))
        else:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=_wire_id(r.call_id),
                                name=r.name,
                                response={"error": r.content} if r.is_error else {"result": r.content},
                            )
                        )
                        for r in message.results
                    ],
                )
            )
    return contents


SYNTHETIC_ID_PREFIX = "gemini_call_"


def _wire_id(call_id: str) -> str | None:
    """Vertex a veces no da id a la function call. El id sintético vive solo en la traza."""
    return None if call_id.startswith(SYNTHETIC_ID_PREFIX) else call_id


def _map_error(exc: Exception) -> ProviderError:
    if isinstance(exc, genai_errors.APIError):
        code = exc.code
        if code == 429:
            return ProviderError(PROVIDER, "rate_limit", str(exc), retryable=True, status_code=code)
        if code in (401, 403):
            return ProviderError(PROVIDER, "auth", str(exc), status_code=code)
        if code >= 500:
            return ProviderError(PROVIDER, "server", str(exc), retryable=True, status_code=code)
        return ProviderError(PROVIDER, "bad_request", str(exc), status_code=code)
    if isinstance(exc, auth_exceptions.GoogleAuthError):
        return ProviderError(PROVIDER, "auth", str(exc))
    if isinstance(exc, httpx.TransportError):
        return ProviderError(PROVIDER, "network", str(exc), retryable=True)
    return ProviderError(PROVIDER, "bad_response", f"{type(exc).__name__}: {exc}")


def _finish(raw: str | None, has_calls: bool) -> FinishReason:
    if raw in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
        return "tool_calls" if has_calls else "stop"
    if raw.startswith("PROMPT_BLOCKED"):
        return "content_filter"
    if raw == "MAX_TOKENS":
        return "length"
    if raw in _CONTENT_FILTER:
        return "content_filter"
    if raw in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE"):
        return "error"
    return "other"


class GeminiProvider:
    name = PROVIDER

    def __init__(
        self,
        client: genai.Client | None = None,
        *,
        project: str | None = None,
        location: str = "global",
        clock: Clock = now,
        attempts: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        self._client = client or genai.Client(vertexai=True, project=project, location=location)
        self._clock = clock
        self._attempts = attempts
        self._retry_delay = retry_delay

    def build_config(self, request: GenerateRequest) -> types.GenerateContentConfig:
        tools: list[types.Tool] | None = None
        if request.tools:
            tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in request.tools
                    ]
                )
            ]
        return types.GenerateContentConfig(
            system_instruction=request.system or None,
            max_output_tokens=request.max_tokens,
            tools=tools,
            # El bucle de agente es nuestro: el SDK no debe ejecutar funciones solo.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def source_for(self, model: str) -> str:
        return live_source(PROVIDER, model)

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        return await with_retries(
            lambda: self._generate_once(request), attempts=self._attempts, base_delay=self._retry_delay
        )

    async def _generate_once(self, request: GenerateRequest) -> ProviderResponse:
        config = self.build_config(request)
        contents = to_native_contents(request.messages)
        t_start = self._clock()
        t_first: float | None = None
        parts: list[types.Part] = []
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        raw_finish: str | None = None
        usage_md: types.GenerateContentResponseUsageMetadata | None = None
        seen_chunk = False
        try:
            stream = await self._client.aio.models.generate_content_stream(  # pyright: ignore[reportUnknownMemberType]
                model=request.model, contents=contents, config=config
            )
            async for chunk in stream:
                seen_chunk = True
                if chunk.usage_metadata is not None:
                    usage_md = chunk.usage_metadata
                feedback = chunk.prompt_feedback
                if feedback is not None and feedback.block_reason is not None:
                    # Prompt bloqueado: no hay candidatos, solo el motivo.
                    raw_finish = "PROMPT_BLOCKED:" + str(feedback.block_reason.value)
                if not chunk.candidates:
                    continue
                candidate = chunk.candidates[0]
                if candidate.finish_reason is not None:
                    raw_finish = str(candidate.finish_reason.value)
                if candidate.content is None or not candidate.content.parts:
                    continue
                for part in candidate.content.parts:
                    parts.append(part)
                    if part.function_call is not None:
                        if t_first is None:
                            t_first = self._clock()
                        fc = part.function_call
                        calls.append(
                            ToolCall(
                                id=fc.id or f"{SYNTHETIC_ID_PREFIX}{uuid.uuid4().hex[:8]}",
                                name=fc.name or "",
                                arguments=dict(fc.args or {}),
                            )
                        )
                    elif part.text and not part.thought:
                        if t_first is None:
                            t_first = self._clock()
                        text_parts.append(part.text)
        except Exception as exc:  # el SDK y httpx lanzan varias jerarquías
            error = exc if isinstance(exc, ProviderError) else _map_error(exc)
            if seen_chunk:
                # Ya hubo salida (y tokens cobrados): reintentar duplicaría costo y rompería el TTFT.
                error.retryable = False
            raise error from exc
        t_end = self._clock()

        usage = _usage(usage_md)
        return ProviderResponse(
            assistant=AssistantMessage(
                text="".join(text_parts),
                tool_calls=tuple(calls),
                provider=PROVIDER,
                native=types.Content(role="model", parts=parts),
            ),
            usage=usage,
            finish_reason=_finish(raw_finish, bool(calls)),
            raw_finish_reason=raw_finish,
            t_start=t_start,
            t_first_token=t_first,
            t_end=t_end,
            source=live_source(PROVIDER, request.model),
        )


def _usage(md: types.GenerateContentResponseUsageMetadata | None) -> Usage:
    if md is None:
        return Usage(reported=False)
    prompt = md.prompt_token_count or 0
    cached = md.cached_content_token_count or 0
    tool_prompt = md.tool_use_prompt_token_count or 0
    candidates = md.candidates_token_count or 0
    thoughts = md.thoughts_token_count or 0
    # prompt_token_count incluye lo cacheado; el razonamiento se cobra como salida.
    return Usage(
        tokens_in=max(prompt - cached, 0) + tool_prompt,
        cache_read=cached,
        cache_write=0,
        tokens_out=candidates + thoughts,
        tokens_reasoning=thoughts,
    )

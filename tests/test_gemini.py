"""Adaptador Gemini (Vertex) con el SDK real y un httpx.MockTransport que sirve SSE."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials

from arena.providers.base import (
    GenerateRequest,
    ProviderError,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from arena.providers.gemini import GeminiProvider
from tests.conftest import Ticker

TOOL = ToolSpec(
    "crear_reserva",
    "Crea una reserva",
    {"type": "object", "properties": {"nombre": {"type": "string"}}, "required": ["nombre"]},
)


def sse_chunks(chunks: list[dict[str, Any]]) -> str:
    return "".join("data: " + json.dumps(c) + "\r\n\r\n" for c in chunks)


TOOL_CALL_CHUNKS = [
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "pienso", "thought": True}]}}]},
    {"candidates": [{"content": {"role": "model", "parts": [{"text": "Creo la reserva."}]}}]},
    {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {"name": "crear_reserva", "args": {"nombre": "Ana"}},
                            "thoughtSignature": "c2lnLWdlbWluaQ==",
                        }
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 40,
            "candidatesTokenCount": 12,
            "thoughtsTokenCount": 30,
            "totalTokenCount": 142,
        },
    },
]

FINAL_CHUNKS = [
    {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "Reserva R-0001 lista."}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 8, "totalTokenCount": 158},
    }
]


class FakeVertex:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def body(self, index: int) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def client(self) -> genai.Client:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return genai.Client(
            vertexai=True,
            project="proyecto-test",
            location="global",
            credentials=Credentials(token="token-falso"),  # pyright: ignore[reportCallIssue]
            http_options=types.HttpOptions(httpx_async_client=http),
        )


def ok(chunks: list[dict[str, Any]]) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_chunks(chunks))


def request(*messages: Any) -> GenerateRequest:
    return GenerateRequest(
        model="gemini-3.5-flash-lite",
        system="Eres un asistente.",
        messages=messages or (UserMessage("Reserva a nombre de Ana"),),
        tools=(TOOL,),
        max_tokens=512,
    )


async def test_stream_tool_call_usage_ttft(ticker: Ticker) -> None:
    fake = FakeVertex([ok(TOOL_CALL_CHUNKS)])
    resp = await GeminiProvider(fake.client(), clock=ticker).generate(request())

    assert resp.assistant.text == "Creo la reserva."  # el texto thought no se mezcla
    call = resp.assistant.tool_calls[0]
    assert call.id.startswith("gemini_call_")  # Vertex no mandó id: sintético solo para la traza
    assert (call.name, call.arguments) == ("crear_reserva", {"nombre": "Ana"})
    assert resp.finish_reason == "tool_calls"
    u = resp.usage
    # prompt incluye caché (100 - 40); el razonamiento se cobra como salida (12 + 30).
    assert (u.tokens_in, u.cache_read, u.cache_write, u.tokens_out, u.tokens_reasoning) == (60, 40, 0, 42, 30)
    # t_start=1000; el chunk "thought" no cuenta; el primer texto visible = 1001.
    assert (resp.t_start, resp.t_first_token, resp.t_end) == (1000.0, 1001.0, 1002.0)

    req = fake.requests[0]
    assert "streamGenerateContent" in str(req.url)
    assert "/projects/proyecto-test/locations/global/" in str(req.url)
    assert req.headers["authorization"] == "Bearer token-falso"
    body = fake.body(0)
    assert body["systemInstruction"]["parts"][0]["text"] == "Eres un asistente."
    assert body["generationConfig"]["maxOutputTokens"] == 512
    declaration = body["tools"][0]["functionDeclarations"][0]
    assert declaration["name"] == "crear_reserva"
    # El SDK lo serializa en snake_case; el JSON de protobuf acepta ambas formas.
    schema = declaration.get("parametersJsonSchema", declaration.get("parameters_json_schema"))
    assert schema == TOOL.parameters


async def test_history_resends_thought_signature_and_function_response() -> None:
    fake = FakeVertex([ok(TOOL_CALL_CHUNKS), ok(FINAL_CHUNKS)])
    provider = GeminiProvider(fake.client())
    first = await provider.generate(request())
    call_id = first.assistant.tool_calls[0].id
    results = ToolResultsMessage((ToolResult(call_id, "crear_reserva", '{"id": "R-0001"}'),))

    second = await provider.generate(request(UserMessage("Reserva a nombre de Ana"), first.assistant, results))

    assert second.assistant.text == "Reserva R-0001 lista."
    assert second.finish_reason == "stop"
    contents = fake.body(1)["contents"]
    model_parts = contents[1]["parts"]
    assert contents[1]["role"] == "model"
    assert any(p.get("thoughtSignature") == "c2lnLWdlbWluaQ==" for p in model_parts)
    response_part = contents[2]["parts"][0]["functionResponse"]
    assert response_part["name"] == "crear_reserva"
    assert "id" not in response_part  # el id sintético no viaja a Vertex
    assert response_part["response"] == {"result": '{"id": "R-0001"}'}


async def test_safety_block_maps_to_content_filter() -> None:
    chunks = [{"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "SAFETY"}]}]
    resp = await GeminiProvider(FakeVertex([ok(chunks)]).client()).generate(request())
    assert resp.finish_reason == "content_filter"
    assert resp.t_first_token is None
    assert resp.usage.tokens_out == 0


async def test_rate_limit_is_retried_then_succeeds() -> None:
    error = {"error": {"code": 429, "message": "cuota", "status": "RESOURCE_EXHAUSTED"}}
    fake = FakeVertex([httpx.Response(429, json=error), ok(FINAL_CHUNKS)])
    resp = await GeminiProvider(fake.client(), attempts=2, retry_delay=0).generate(request())
    assert resp.assistant.text == "Reserva R-0001 lista."
    assert len(fake.requests) == 2


@pytest.mark.parametrize(
    ("status", "kind"), [(429, "rate_limit"), (403, "auth"), (400, "bad_request"), (503, "server")]
)
async def test_errors_are_normalized(status: int, kind: str) -> None:
    error = {"error": {"code": status, "message": "falló", "status": "X"}}
    fake = FakeVertex([httpx.Response(status, json=error)])
    with pytest.raises(ProviderError) as info:
        await GeminiProvider(fake.client(), attempts=1).generate(request())
    assert info.value.kind == kind
    assert info.value.status_code == status


async def test_blocked_prompt_is_content_filter_and_missing_usage_is_flagged() -> None:
    chunks = [{"promptFeedback": {"blockReason": "SAFETY"}}]
    resp = await GeminiProvider(FakeVertex([ok(chunks)]).client()).generate(request())
    assert resp.finish_reason == "content_filter"
    assert resp.raw_finish_reason is not None
    assert resp.raw_finish_reason.startswith("PROMPT_BLOCKED")
    assert resp.usage.reported is False


CRLF = chr(13) + chr(10)


async def test_error_after_partial_output_is_not_retried() -> None:
    class Boom(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[override]
            yield ("data: " + json.dumps(TOOL_CALL_CHUNKS[1]) + CRLF * 2).encode()
            raise httpx.ReadError("conexión cortada")

    fake = FakeVertex([httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Boom())])
    with pytest.raises(ProviderError) as info:
        await GeminiProvider(fake.client(), attempts=3, retry_delay=0).generate(request())
    assert info.value.retryable is False
    assert len(fake.requests) == 1

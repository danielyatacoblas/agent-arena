"""Adaptador Claude contra un servidor falso (httpx2.MockTransport) con SSE real del SDK."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic

from arena.providers.base import (
    GenerateRequest,
    ProviderError,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from arena.providers.claude import ClaudeProvider
from tests.conftest import Ticker, sse

TOOL = ToolSpec(
    "buscar_disponibilidad",
    "Busca horarios",
    {
        "type": "object",
        "properties": {"fecha": {"type": "string"}, "personas": {"type": "integer"}},
        "required": ["fecha", "personas"],
    },
)


def tool_use_stream() -> str:
    return sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-5-5",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 120,
                            "cache_creation_input_tokens": 30,
                            "cache_read_input_tokens": 50,
                            "output_tokens": 1,
                        },
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "sig-123"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "Busco horarios."},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "buscar_disponibilidad",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "input_json_delta", "partial_json": '{"fecha": "2026-12-12",'},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "input_json_delta", "partial_json": ' "personas": 4}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 42},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


class FakeAnthropic:
    def __init__(self, responses: list[httpx2.Response]) -> None:
        self.responses = responses
        self.bodies: list[dict[str, Any]] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        return self.responses.pop(0)

    def client(self) -> AsyncAnthropic:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))
        return AsyncAnthropic(api_key="test-key", http_client=http, max_retries=0)


def ok_stream(body: str) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def request(*messages: Any) -> GenerateRequest:
    return GenerateRequest(
        model="claude-haiku-5-5",
        system="Eres un asistente de reservas.",
        messages=messages or (UserMessage("Reserva para 4"),),
        tools=(TOOL,),
        max_tokens=1024,
    )


async def test_tool_call_usage_and_ttft(ticker: Ticker) -> None:
    fake = FakeAnthropic([ok_stream(tool_use_stream())])
    provider = ClaudeProvider(fake.client(), clock=ticker)

    resp = await provider.generate(request())

    assert resp.assistant.text == "Busco horarios."
    assert len(resp.assistant.tool_calls) == 1
    call = resp.assistant.tool_calls[0]
    assert (call.id, call.name, call.arguments) == (
        "toolu_1",
        "buscar_disponibilidad",
        {"fecha": "2026-12-12", "personas": 4},
    )
    assert resp.finish_reason == "tool_calls"
    assert resp.raw_finish_reason == "tool_use"
    # input_tokens de Claude ya viene sin caché: no se resta nada.
    u = resp.usage
    assert (u.tokens_in, u.cache_read, u.cache_write, u.tokens_out) == (120, 50, 30, 42)
    assert u.tokens_reasoning is None
    # Reloj: t_start=1000, primer delta de texto=1001, fin=1002. El thinking no cuenta.
    assert (resp.t_start, resp.t_first_token, resp.t_end) == (1000.0, 1001.0, 1002.0)


async def test_request_shape_has_no_sampling_params() -> None:
    fake = FakeAnthropic([ok_stream(tool_use_stream())])
    await ClaudeProvider(fake.client()).generate(request())

    body = fake.bodies[0]
    assert body["model"] == "claude-haiku-5-5"
    assert body["system"] == "Eres un asistente de reservas."
    assert body["stream"] is True
    assert "temperature" not in body
    assert body["tools"][0]["input_schema"] == TOOL.parameters
    assert body["tools"][0]["eager_input_streaming"] is True


async def test_history_keeps_thinking_signature_and_groups_tool_results() -> None:
    final = sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_2",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-5-5",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 200, "output_tokens": 1},
                    },
                },
            ),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Listo."},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )
    fake = FakeAnthropic([ok_stream(tool_use_stream()), ok_stream(final)])
    provider = ClaudeProvider(fake.client())
    first = await provider.generate(request())
    results = ToolResultsMessage((ToolResult("toolu_1", "buscar_disponibilidad", '{"horarios": []}'),))

    second = await provider.generate(request(UserMessage("Reserva para 4"), first.assistant, results))

    assert second.finish_reason == "stop"
    assert second.usage.cache_read == 0  # campos de caché ausentes = 0
    messages = fake.bodies[1]["messages"]
    assistant = messages[1]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-123"}
    assert assistant["content"][2]["type"] == "tool_use"
    assert messages[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": '{"horarios": []}',
                "is_error": False,
            }
        ],
    }


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [(429, "rate_limit", True), (401, "auth", False), (400, "bad_request", False), (529, "server", True)],
)
async def test_http_errors_are_normalized(status: int, kind: str, retryable: bool) -> None:
    error = {"type": "error", "error": {"type": "x_error", "message": "falló"}}
    fake = FakeAnthropic([httpx2.Response(status, json=error)])

    with pytest.raises(ProviderError) as info:
        await ClaudeProvider(fake.client()).generate(request())

    assert info.value.kind == kind
    assert info.value.retryable is retryable
    assert info.value.provider == "claude"

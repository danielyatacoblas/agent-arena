"""Adaptador Ollama contra un servidor falso NDJSON (sin Ollama instalado)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from arena.providers.base import (
    AssistantMessage,
    GenerateRequest,
    ProviderError,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from arena.providers.ollama import OllamaProvider, ollama_name, ollama_source
from arena.providers.pricing import PriceTable
from tests.conftest import Ticker

TOOL = ToolSpec("listar_reservas", "Lista", {"type": "object", "properties": {"nombre": {"type": "string"}}})
MODEL = "ollama/qwen3:4b"


def ndjson(lines: list[dict[str, Any]]) -> httpx.Response:
    return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines) + "\n")


class FakeOllama:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def provider(self, **kwargs: Any) -> OllamaProvider:
        options: dict[str, Any] = {"retry_delay": 0.0, **kwargs}
        return OllamaProvider(
            host="http://127.0.0.1:11434",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)),
            **options,
        )


def request(*messages: Any) -> GenerateRequest:
    return GenerateRequest(
        model=MODEL,
        system="sistema",
        messages=messages or (UserMessage("hola"),),
        tools=(TOOL,),
        max_tokens=128,
    )


def test_names_and_source() -> None:
    assert ollama_name(MODEL) == "qwen3:4b"
    assert ollama_source(MODEL) == "ollama:qwen3:4b"


async def test_stream_text_tool_calls_usage(ticker: Ticker) -> None:
    fake = FakeOllama(
        [
            ndjson(
                [
                    {"message": {"role": "assistant", "content": "", "thinking": "pienso"}, "done": False},
                    {"message": {"role": "assistant", "content": "Busco."}, "done": False},
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "listar_reservas", "arguments": {"nombre": "Ana"}}}],
                        },
                        "done": False,
                    },
                    {
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 50,
                        "eval_count": 12,
                    },
                ]
            )
        ]
    )
    resp = await fake.provider(clock=ticker).generate(request())
    assert resp.assistant.text == "Busco."
    assert [(c.name, c.arguments) for c in resp.assistant.tool_calls] == [("listar_reservas", {"nombre": "Ana"})]
    assert resp.finish_reason == "tool_calls"
    assert (resp.usage.tokens_in, resp.usage.tokens_out, resp.usage.reported) == (50, 12, True)
    assert resp.source == "ollama:qwen3:4b"
    assert (resp.t_start, resp.t_first_token, resp.t_end) == (1000.0, 1001.0, 1002.0)  # thinking no cuenta
    body = json.loads(fake.requests[0].content)
    assert body["model"] == "qwen3:4b"
    assert body["options"] == {"num_predict": 128}
    assert body["messages"][0] == {"role": "system", "content": "sistema"}
    assert str(fake.requests[0].url) == "http://127.0.0.1:11434/api/chat"


async def test_history_format() -> None:
    fake = FakeOllama([ndjson([{"message": {"content": "listo"}, "done": True, "done_reason": "stop"}])])
    assistant = AssistantMessage("", (ToolCall("c0", "listar_reservas", {"nombre": "Ana"}),), provider="ollama")
    results = ToolResultsMessage((ToolResult("c0", "listar_reservas", '{"reservas": []}'),))
    await fake.provider().generate(request(UserMessage("hola"), assistant, results))
    messages = json.loads(fake.requests[0].content)["messages"]
    assert messages[2]["tool_calls"] == [{"function": {"name": "listar_reservas", "arguments": {"nombre": "Ana"}}}]
    assert messages[3] == {"role": "tool", "content": '{"reservas": []}', "tool_name": "listar_reservas"}


async def test_length_and_cut_stream() -> None:
    fake = FakeOllama([ndjson([{"message": {"content": "a"}, "done": True, "done_reason": "length", "eval_count": 3}])])
    resp = await fake.provider().generate(request())
    assert resp.finish_reason == "length"

    cut = FakeOllama([ndjson([{"message": {"content": "a"}, "done": False}])])
    resp = await cut.provider().generate(request())
    assert resp.finish_reason == "other"
    assert resp.usage.reported is False


async def test_errors() -> None:
    fake = FakeOllama([httpx.Response(404, text='{"error":"model not found"}')])
    with pytest.raises(ProviderError) as info:
        await fake.provider(attempts=1).generate(request())
    assert info.value.kind == "bad_request"

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("rechazada", request=request)

    down = OllamaProvider(http_client=httpx.AsyncClient(transport=httpx.MockTransport(refuse)), attempts=1)
    with pytest.raises(ProviderError) as info2:
        await down.generate(request())
    assert info2.value.kind == "network"
    assert "Ollama no responde" in str(info2.value)


def test_ollama_is_free(prices: PriceTable) -> None:
    from arena.providers.base import Usage

    cost = prices.cost(MODEL, Usage(tokens_in=10_000, tokens_out=10_000))
    assert cost is not None
    assert cost.usd == 0.0
    assert prices.provider_for(MODEL) == "ollama"


async def test_variants_change_options_but_not_source() -> None:
    from arena.providers.ollama import parse_variant

    variant = parse_variant("ollama/qwen3:4b?temperature=0.7&think=false&label=ace")
    assert (variant.name, variant.options, variant.think, variant.label) == (
        "qwen3:4b",
        {"temperature": 0.7},
        False,
        "ace",
    )
    with pytest.raises(ValueError, match="desconocido"):
        parse_variant("ollama/qwen3:4b?top_k=3")

    fake = FakeOllama([ndjson([{"message": {"content": "a"}, "done": True, "done_reason": "stop"}])])
    model = "ollama/qwen3:4b?temperature=0.7&think=false&label=ace"
    resp = await fake.provider().generate(
        GenerateRequest(model=model, system="", messages=(UserMessage("x"),), max_tokens=64)
    )
    body = json.loads(fake.requests[0].content)
    assert body["model"] == "qwen3:4b"
    assert body["options"] == {"num_predict": 64, "temperature": 0.7}
    assert body["think"] is False
    assert "label" not in json.dumps(body)
    assert resp.source == "ollama:qwen3:4b"

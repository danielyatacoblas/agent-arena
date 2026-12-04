"""Adaptador DeepSeek en Vertex MaaS contra un servidor falso compatible con Chat Completions."""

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
from arena.providers.deepseek_vertex import DeepSeekVertexProvider, endpoint_url
from tests.conftest import Ticker, sse

TOOL = ToolSpec("listar_reservas", "Lista reservas", {"type": "object", "properties": {}})
MODEL = "deepseek-v4.1-flash-maas"


def chunk(delta: dict[str, Any] | None = None, finish: str | None = None, **extra: Any) -> dict[str, Any]:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return {"id": "c1", "object": "chat.completion.chunk", "model": MODEL, "choices": choices, **extra}


def body_for(chunks: list[dict[str, Any]], done: bool = True) -> str:
    events: list[tuple[str | None, dict[str, Any] | str]] = [(None, c) for c in chunks]
    if done:
        events.append((None, "[DONE]"))
    return sse(events)


TOOL_STREAM = [
    chunk({"role": "assistant", "content": ""}),
    chunk({"reasoning_content": "pienso"}),
    chunk({"content": "Reviso "}),
    chunk({"content": "dos cosas."}),
    chunk(
        {
            "tool_calls": [
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "listar_reservas"}},
            ]
        }
    ),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"nombre": '}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Ana"}'}}]}),
    chunk(
        {
            "tool_calls": [
                {
                    "index": 1,
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "listar_reservas", "arguments": '{"nombre": "Luis"}'},
                }
            ]
        }
    ),
    chunk({}, finish="tool_calls"),
    chunk(
        None,
        usage={
            "prompt_tokens": 300,
            "completion_tokens": 50,
            "total_tokens": 350,
            "prompt_tokens_details": {"cached_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 20},
        },
    ),
]


class FakeMaaS:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def provider(self, **kwargs: Any) -> DeepSeekVertexProvider:
        async def token() -> str:
            return "adc-token-falso"

        options: dict[str, Any] = {"attempts": 1, "retry_delay": 0.0, **kwargs}
        return DeepSeekVertexProvider(
            project="proyecto-test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler)),
            token_provider=token,
            **options,
        )


def ok(text: str) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)


def request(*messages: Any) -> GenerateRequest:
    return GenerateRequest(
        model=MODEL,
        system="Eres un asistente.",
        messages=messages or (UserMessage("Lista reservas de Ana y Luis"),),
        tools=(TOOL,),
        max_tokens=256,
    )


def test_endpoint_url_global_and_regional() -> None:
    assert endpoint_url("p", "global") == (
        "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi/chat/completions"
    )
    assert endpoint_url("p", "us-central1").startswith("https://us-central1-aiplatform.googleapis.com/")


async def test_parallel_tool_calls_split_across_chunks(ticker: Ticker) -> None:
    fake = FakeMaaS([ok(body_for(TOOL_STREAM))])
    resp = await fake.provider(clock=ticker).generate(request())

    assert resp.assistant.text == "Reviso dos cosas."
    assert [(c.id, c.name, c.arguments) for c in resp.assistant.tool_calls] == [
        ("call_a", "listar_reservas", {"nombre": "Ana"}),
        ("call_b", "listar_reservas", {"nombre": "Luis"}),
    ]
    assert resp.finish_reason == "tool_calls"
    u = resp.usage
    assert (u.tokens_in, u.cache_read, u.cache_write, u.tokens_out, u.tokens_reasoning) == (
        200,
        100,
        0,
        50,
        20,
    )
    # El delta de razonamiento no cuenta como primer token.
    assert (resp.t_start, resp.t_first_token, resp.t_end) == (1000.0, 1001.0, 1002.0)

    req = fake.requests[0]
    assert str(req.url) == endpoint_url("proyecto-test")
    assert req.headers["authorization"] == "Bearer adc-token-falso"
    body = json.loads(req.content)
    assert body["model"] == MODEL
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["messages"][0] == {"role": "system", "content": "Eres un asistente."}
    assert body["tools"][0]["function"]["name"] == "listar_reservas"


async def test_history_uses_openai_tool_messages() -> None:
    fake = FakeMaaS([ok(body_for([chunk({"content": "ok"}, finish="stop")]))])
    assistant = AssistantMessage(
        text="", tool_calls=(ToolCall("call_a", "listar_reservas", {"nombre": "Ana"}),), provider="x"
    )
    results = ToolResultsMessage((ToolResult("call_a", "listar_reservas", '{"reservas": []}'),))

    resp = await fake.provider().generate(request(UserMessage("hola"), assistant, results))

    assert resp.finish_reason == "stop"
    messages = json.loads(fake.requests[0].content)["messages"]
    assert messages[2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_a",
                "type": "function",
                "function": {"name": "listar_reservas", "arguments": '{"nombre": "Ana"}'},
            }
        ],
    }
    assert messages[3] == {"role": "tool", "tool_call_id": "call_a", "content": '{"reservas": []}'}


async def test_malformed_tool_arguments_are_kept_as_parse_error() -> None:
    stream = [
        chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "listar_reservas"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"nombre": "Ana"'}}]}),
        chunk({}, finish="tool_calls"),
    ]
    resp = await FakeMaaS([ok(body_for(stream))]).provider().generate(request())
    call = resp.assistant.tool_calls[0]
    assert call.arguments == {}
    assert call.parse_error is not None
    assert "JSON" in call.parse_error


async def test_missing_usage_gives_zero_and_without_done_still_ends() -> None:
    stream = [chunk({"content": "hola"}), chunk({}, finish="length")]
    resp = await FakeMaaS([ok(body_for(stream, done=False))]).provider().generate(request())
    assert resp.finish_reason == "length"
    assert resp.usage.tokens_out == 0


async def test_rate_limit_retried_then_ok() -> None:
    fake = FakeMaaS(
        [
            httpx.Response(429, json={"error": {"message": "cuota"}}),
            httpx.Response(503, text="ocupado"),
            ok(body_for([chunk({"content": "listo"}, finish="stop")])),
        ]
    )
    resp = await fake.provider(attempts=3).generate(request())
    assert resp.assistant.text == "listo"
    assert len(fake.requests) == 3


async def test_bad_request_is_not_retried() -> None:
    fake = FakeMaaS([httpx.Response(400, text="modelo inválido"), httpx.Response(200)])
    with pytest.raises(ProviderError) as info:
        await fake.provider(attempts=3).generate(request())
    assert info.value.kind == "bad_request"
    assert "modelo inválido" in str(info.value)
    assert len(fake.requests) == 1


async def test_error_inside_stream_and_broken_json() -> None:
    error_stream = body_for([chunk({"content": "a"}), {"error": {"message": "interno"}}])
    with pytest.raises(ProviderError) as info:
        await FakeMaaS([ok(error_stream)]).provider().generate(request())
    assert info.value.kind == "bad_response"

    broken = "data: {no es json\n\n"
    with pytest.raises(ProviderError) as info2:
        await FakeMaaS([ok(broken)]).provider().generate(request())
    assert info2.value.kind == "bad_response"


async def test_auth_failure_from_token_provider() -> None:
    async def no_creds() -> str:
        raise RuntimeError("sin ADC")

    provider = DeepSeekVertexProvider(project="p", token_provider=no_creds, attempts=1)
    with pytest.raises(ProviderError) as info:
        await provider.generate(request())
    assert info.value.kind == "auth"


async def test_network_error_is_retryable() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin red", request=request)

    async def token() -> str:
        return "t"

    provider = DeepSeekVertexProvider(
        project="p",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(boom)),
        token_provider=token,
        attempts=1,
    )
    with pytest.raises(ProviderError) as info:
        await provider.generate(request())
    assert info.value.kind == "network"
    assert info.value.retryable


async def test_reasoning_is_kept_native_and_only_resent_when_enabled() -> None:
    fake = FakeMaaS([ok(body_for(TOOL_STREAM)), ok(body_for([chunk({"content": "ok"}, finish="stop")]))])
    provider = fake.provider(send_reasoning_back=True)
    first = await provider.generate(request())
    assert first.assistant.native == {"reasoning_content": "pienso"}
    results = ToolResultsMessage(tuple(ToolResult(c.id, c.name, "{}") for c in first.assistant.tool_calls))
    await provider.generate(request(UserMessage("x"), first.assistant, results))
    sent = json.loads(fake.requests[1].content)["messages"][2]
    assert sent["reasoning_content"] == "pienso"

    plain = FakeMaaS([ok(body_for([chunk({"content": "ok"}, finish="stop")]))])
    await plain.provider().generate(request(UserMessage("x"), first.assistant, results))
    assert "reasoning_content" not in json.loads(plain.requests[0].content)["messages"][2]


async def test_missing_usage_is_flagged_and_bad_shapes_are_bad_response() -> None:
    resp = await FakeMaaS([ok(body_for([chunk({"content": "a"}, finish="stop")]))]).provider().generate(request())
    assert resp.usage.reported is False

    bad = body_for([{"choices": ["no soy un dict"]}])
    with pytest.raises(ProviderError) as info:
        await FakeMaaS([ok(bad)]).provider().generate(request())
    assert info.value.kind == "bad_response"
    assert info.value.retryable is False


def test_adc_expiry_naive_is_read_as_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    import datetime as dt

    from arena.providers.deepseek_vertex import AdcTokenProvider

    class Creds:
        token = "viejo"
        refreshed = 0

        def __init__(self, expiry: dt.datetime) -> None:
            self.expiry = expiry

        def refresh(self, _request: object) -> None:
            self.refreshed += 1
            self.token = "nuevo"

    expired = Creds(dt.datetime.now(dt.UTC).replace(tzinfo=None) - dt.timedelta(minutes=1))
    provider = AdcTokenProvider()
    provider._credentials = expired  # pyright: ignore[reportPrivateUsage]
    assert provider._token_sync() == "nuevo"  # pyright: ignore[reportPrivateUsage]
    assert expired.refreshed == 1

    valid = Creds(dt.datetime.now(dt.UTC).replace(tzinfo=None) + dt.timedelta(minutes=30))
    provider._credentials = valid  # pyright: ignore[reportPrivateUsage]
    assert provider._token_sync() == "viejo"  # pyright: ignore[reportPrivateUsage]
    assert valid.refreshed == 0

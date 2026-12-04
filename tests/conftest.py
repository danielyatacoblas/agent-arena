"""Fixtures comunes. Toda conexión de red fuera de localhost falla: ningún test puede gastar."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from typing import Any

import pytest

from arena.providers.pricing import PriceTable, load_pricing

_LOCAL = {"127.0.0.1", "::1", "localhost"}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _host(address: Any) -> str:
    return str(address[0]) if isinstance(address, tuple) else str(address)


def _guarded_connect(self: socket.socket, address: Any) -> None:
    if _host(address) not in _LOCAL:
        raise RuntimeError(f"red bloqueada en tests: {address!r}")
    _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
    if _host(address) not in _LOCAL:
        raise RuntimeError(f"red bloqueada en tests: {address!r}")
    return _real_connect_ex(self, address)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    for env in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ARENA_GCP_PROJECT", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(env, raising=False)


@pytest.fixture
def prices() -> PriceTable:
    return load_pricing()


class Ticker:
    """Reloj falso: cada llamada avanza 1 segundo. Hace el TTFT determinista."""

    def __init__(self, start: float = 1000.0) -> None:
        self.value = start - 1.0

    def __call__(self) -> float:
        self.value += 1.0
        return self.value


@pytest.fixture
def ticker() -> Ticker:
    return Ticker()


def sse(events: list[tuple[str | None, dict[str, Any] | str]]) -> str:
    """Arma un cuerpo SSE. ``event`` None = solo línea ``data:``."""
    out: list[str] = []
    for event, data in events:
        if event:
            out.append(f"event: {event}")
        payload = data if isinstance(data, str) else json.dumps(data)
        out.append(f"data: {payload}")
        out.append("")
    return "\n".join(out) + "\n"


Handler = Callable[[Any], Any]

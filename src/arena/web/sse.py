"""Sesiones de corrida y Server-Sent Events, sin depender del servidor (se prueba en unidad).

Cada sesión guarda su historial de eventos: quien se conecta tarde (o reconecta con
``Last-Event-ID``) recibe lo que falta y no duplica filas. El generador termina tras ``done``.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

KEEPALIVE = ": keepalive\n\n"


def format_sse(event: str | None, data: Any, *, event_id: int | None = None) -> str:
    """Un mensaje SSE. ``data`` no-str va como JSON; varias líneas, varias ``data:``."""
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event:
        lines.append(f"event: {event}")
    lines.extend(f"data: {line}" for line in payload.split("\n"))
    return "\n".join(lines) + "\n\n"


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: dict[str, Any]


@dataclass
class Column:
    model: str
    source: str
    badge: str


@dataclass
class Session:
    id: str
    task_id: str
    mode: str
    columns: list[Column]
    mode_note: str | None = None
    created_at: float = field(default_factory=time.time)
    events: list[SseEvent] = field(default_factory=list[SseEvent])
    done: bool = False
    _cond: asyncio.Condition | None = None

    def _condition(self) -> asyncio.Condition:
        # Se crea dentro del event loop que la usa.
        if self._cond is None:
            self._cond = asyncio.Condition()
        return self._cond

    def column_of(self, model: str) -> int:
        for index, column in enumerate(self.columns):
            if column.model == model:
                return index
        return -1

    async def publish(self, event: str, data: dict[str, Any]) -> None:
        if self.done:
            return
        self.events.append(SseEvent(event, data))
        if event == "done":
            self.done = True
        cond = self._condition()
        async with cond:
            cond.notify_all()

    async def wait_beyond(self, count: int, wait_s: float) -> bool:
        """Espera a que haya más de ``count`` eventos. ``False`` si venció el tiempo."""
        if len(self.events) > count:
            return True
        cond = self._condition()
        async with cond:
            try:
                await asyncio.wait_for(cond.wait_for(lambda: len(self.events) > count), wait_s)
            except TimeoutError:
                return False
        return True


async def stream_session(session: Session, *, after: int = -1, keepalive_s: float = 15.0) -> AsyncGenerator[str]:
    """Eventos con id > ``after``; comentarios keepalive mientras espera; termina tras ``done``."""
    index = max(after + 1, 0)
    while True:
        while index < len(session.events):
            ev = session.events[index]
            yield format_sse(ev.event, ev.data, event_id=index)
            index += 1
            if ev.event == "done":
                return
        if session.done:
            return
        if not await session.wait_beyond(index, keepalive_s):
            yield KEEPALIVE


class SessionRegistry:
    """Sesiones en memoria. Guarda las últimas ``max_sessions``; descarta primero las terminadas."""

    def __init__(self, max_sessions: int = 50) -> None:
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def create(self, *, task_id: str, mode: str, columns: list[Column], mode_note: str | None = None) -> Session:
        session = Session(id=uuid.uuid4().hex, task_id=task_id, mode=mode, columns=columns, mode_note=mode_note)
        self._sessions[session.id] = session
        self._evict()
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def __len__(self) -> int:
        return len(self._sessions)

    def _evict(self) -> None:
        while len(self._sessions) > self.max_sessions:
            victim = next((sid for sid, s in self._sessions.items() if s.done), None)
            if victim is None:
                return
            del self._sessions[victim]

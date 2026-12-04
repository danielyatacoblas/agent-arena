"""SSE y sesiones sin servidor."""

from __future__ import annotations

import asyncio

from arena.web.sse import KEEPALIVE, Column, Session, SessionRegistry, format_sse, stream_session


def test_format_sse() -> None:
    assert format_sse("step", {"a": 1}) == 'event: step\ndata: {"a":1}\n\n'
    assert format_sse(None, "x\ny", event_id=3) == "id: 3\ndata: x\ndata: y\n\n"
    assert "ñ" in format_sse("done", {"t": "ñ"})


def _session(reg: SessionRegistry | None = None) -> Session:
    reg = reg if reg is not None else SessionRegistry()
    return reg.create(task_id="t", mode="fake", columns=[Column("m", "synthetic", "sintético")])


async def test_stream_ends_after_done_and_resumes() -> None:
    session = _session()
    await session.publish("step", {"column": 0})
    await session.publish("step", {"column": 0})
    await session.publish("done", {"runs": []})
    await session.publish("step", {"column": 0})  # tras done se ignora
    chunks = [c async for c in stream_session(session)]
    assert [c.split("\n")[1] for c in chunks] == ["event: step", "event: step", "event: done"]
    resumed = [c async for c in stream_session(session, after=1)]
    assert len(resumed) == 1
    assert resumed[0].startswith("id: 2\nevent: done")


async def test_stream_waits_and_keepalive() -> None:
    session = _session()
    gen = stream_session(session, keepalive_s=0)
    assert await anext(gen) == KEEPALIVE
    waiter = asyncio.ensure_future(anext(stream_session(session, keepalive_s=5)))
    await asyncio.sleep(0)
    await session.publish("step", {"column": 0})
    assert "event: step" in await waiter
    await gen.aclose()


def test_registry_evicts_finished_first() -> None:
    reg = SessionRegistry(max_sessions=2)
    first = _session(reg)
    first.done = True
    second = _session(reg)
    third = _session(reg)
    assert reg.get(first.id) is None
    assert reg.get(second.id) is not None
    assert reg.get(third.id) is not None
    assert len(reg) == 2

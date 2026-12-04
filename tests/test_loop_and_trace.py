"""Bucle de agente + esquema de traza + almacenamiento, con proveedor guionado (sin red)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena.agent.loop import run_agent, run_side_by_side
from arena.agent.tasks import AgentTask, load_task
from arena.providers.base import (
    AssistantMessage,
    GenerateRequest,
    ProviderError,
    ToolCall,
    ToolResultsMessage,
    Usage,
    UserMessage,
    request_hash,
)
from arena.providers.fake import ScriptedProvider, ScriptedTurn, reservas_demo_script
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunTrace
from arena.trace.store import TraceStore

ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = ROOT / "datasets" / "smoke" / "reservas-001.yaml"


@pytest.fixture
def task() -> AgentTask:
    return load_task(TASK_PATH)


async def test_demo_run_produces_full_trace(task: AgentTask, prices: PriceTable) -> None:
    provider = ScriptedProvider(reservas_demo_script())
    run = await run_agent(provider, "claude-haiku-5-5", task, prices, run_id="r1")

    assert run.status == "ok"
    assert run.final_text.startswith("Listo: reserva R-0001")
    assert len(run.steps) == 4
    assert [len(s.tool_calls) for s in run.steps] == [1, 1, 1, 0]
    failed = run.steps[1].tool_calls[0]
    assert failed.tool_name == "crear_reserva"
    assert failed.is_error  # fallo inyectado en la primera llamada
    assert not run.steps[2].tool_calls[0].is_error
    assert run.env_final_state["reservas"][0]["id"] == "R-0001"

    step = run.steps[0]
    assert step.provider == "fake"
    assert step.model_id == "claude-haiku-5-5"
    assert step.ttft_ms == pytest.approx(50.0)
    assert step.latency_ms == pytest.approx(200.0)
    assert step.cost_usd == pytest.approx((100 * 0.10 + 20 * 0.50) / 1e6)
    assert step.price_verified
    assert step.tool_calls[0].tool_result_hash.startswith("sha256:")
    assert len({s.request_hash for s in run.steps}) == 4
    assert run.tokens == {"in": 400, "cache_read": 0, "cache_write": 0, "out": 80, "reasoning": 0}
    assert run.cost_usd == pytest.approx(4 * step.cost_usd)  # type: ignore[operator]
    assert run.tool_call_count == 3

    # El modelo recibió el resultado de error y luego el éxito.
    last_request = provider.requests[-1]
    tool_messages = [m for m in last_request.messages if isinstance(m, ToolResultsMessage)]
    assert len(tool_messages) == 3
    assert tool_messages[1].results[0].is_error
    assert last_request.system == task.system
    assert {t.name for t in last_request.tools} >= {"buscar_disponibilidad", "crear_reserva"}


async def test_max_steps(task: AgentTask, prices: PriceTable) -> None:
    looping = [ScriptedTurn(tool_calls=(ToolCall(f"c{i}", "listar_reservas", {"nombre": "Ana"}),)) for i in range(10)]
    run = await run_agent(ScriptedProvider(looping), "claude-haiku-5-5", task, prices)
    assert run.status == "max_steps"
    assert len(run.steps) == task.max_steps


async def test_provider_error_keeps_previous_steps(task: AgentTask, prices: PriceTable) -> None:
    turns = [
        ScriptedTurn(tool_calls=(ToolCall("c0", "listar_reservas", {"nombre": "Ana"}),)),
        ScriptedTurn(error=ProviderError("fake", "rate_limit", "cuota", retryable=True)),
    ]
    run = await run_agent(ScriptedProvider(turns), "claude-haiku-5-5", task, prices)
    assert run.status == "error"
    assert run.error is not None
    assert "rate_limit" in run.error
    assert len(run.steps) == 1


async def test_truncated_tool_call_is_not_executed(task: AgentTask, prices: PriceTable) -> None:
    turns = [
        ScriptedTurn(
            tool_calls=(ToolCall("c0", "crear_reserva", {"nombre": "Ana"}),),
            finish_reason="length",
        )
    ]
    run = await run_agent(ScriptedProvider(turns), "claude-haiku-5-5", task, prices)
    assert run.status == "truncated"
    assert run.steps[0].tool_calls == []
    assert run.env_final_state["llamadas"] == {}


async def test_unknown_model_cost_is_none(task: AgentTask, prices: PriceTable) -> None:
    run = await run_agent(ScriptedProvider([ScriptedTurn(text="hola")]), "modelo-x", task, prices)
    assert run.status == "ok"
    assert run.cost_usd is None
    assert not run.price_verified


async def test_side_by_side_isolates_environments(task: AgentTask, prices: PriceTable) -> None:
    pairs = [
        (ScriptedProvider(reservas_demo_script()), "claude-haiku-5-5"),
        (ScriptedProvider(reservas_demo_script()), "gemini-3.5-flash-lite"),
        (ScriptedProvider(reservas_demo_script()), "deepseek-v4.1-flash-maas"),
    ]
    runs = await run_side_by_side(pairs, task, prices)
    assert [r.model_id for r in runs] == [m for _, m in pairs]
    # Cada corrida tiene su entorno: todas crean R-0001 y ven el fallo inyectado.
    assert all(r.env_final_state["reservas"][0]["id"] == "R-0001" for r in runs)
    assert not runs[1].price_verified
    assert runs[0].price_verified


async def test_store_roundtrip(tmp_path: Path, task: AgentTask, prices: PriceTable) -> None:
    run = await run_agent(ScriptedProvider(reservas_demo_script()), "claude-haiku-5-5", task, prices)
    store = TraceStore(tmp_path / "runs")
    store.save(run)
    store.save(run)  # idempotente en SQLite, append en JSONL

    from_jsonl = store.load_jsonl()
    assert len(from_jsonl) == 2
    assert from_jsonl[0] == RunTrace.model_validate_json(run.model_dump_json())
    from_db = store.load_db(run.run_id)
    assert from_db is not None
    assert from_db.cost_usd == run.cost_usd

    import sqlite3

    conn = sqlite3.connect(store.db_path)
    try:
        n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        steps = conn.execute(
            "SELECT step, tokens_in, tool_names FROM steps WHERE run_id = ? ORDER BY step", (run.run_id,)
        ).fetchall()
    finally:
        conn.close()
    assert n_runs == 1
    assert steps[1] == (1, 100, '["crear_reserva"]')
    assert store.load_db("no-existe") is None


def test_request_hash_ignores_native_and_is_stable() -> None:
    def req(native: object) -> GenerateRequest:
        return GenerateRequest(
            model="m",
            system="s",
            messages=(UserMessage("hola"), AssistantMessage("x", provider="claude", native=native)),
        )

    assert request_hash("claude", req([{"type": "thinking"}])) == request_hash("claude", req(None))
    assert request_hash("claude", req(None)) != request_hash("gemini", req(None))


def test_usage_prompt_total() -> None:
    assert Usage(tokens_in=1, cache_read=2, cache_write=3, tokens_out=9).prompt_total == 6

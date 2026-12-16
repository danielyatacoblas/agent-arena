"""UI web con TestClient: páginas, corrida sintética por SSE, límites, leaderboard y trazas."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from arena.agent.loop import run_agent
from arena.agent.tasks import load_task
from arena.providers.fake import ScriptedProvider, reservas_demo_script
from arena.providers.pricing import PriceTable
from arena.providers.replay import Cassette, RecordingProvider
from arena.web import commands
from arena.web.app import create_app, load_leaderboard, source_badge
from arena.web.limits import Limits, LimitsConfig, SpendLedger

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "datasets" / "smoke"
MODELS = ["claude-haiku-5-5", "gemini-3.5-flash-lite", "deepseek-v4.1-flash-maas"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in ("ARENA_MODE", "ARENA_KILL", "ARENA_DAILY_CAP_USD", "ARENA_MONTHLY_CAP_USD"):
        monkeypatch.delenv(env, raising=False)


def build(tmp_path: Path, prices: PriceTable, **kwargs: Any) -> FastAPI:
    kwargs.setdefault("realtime", False)
    kwargs.setdefault("tasks_dir", SMOKE)
    kwargs.setdefault("include_suites", False)
    return create_app(store_dir=tmp_path / "runs", prices=prices, **kwargs)


@pytest.fixture
def client(tmp_path: Path, prices: PriceTable) -> Iterator[TestClient]:
    with TestClient(build(tmp_path, prices)) as c:
        yield c


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.split("\n\n"):
        name, data = "", []
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
        if name:
            events.append((name, json.loads("\n".join(data))))
    return events


def start_run(client: TestClient, **form: Any) -> str:
    data: dict[str, Any] = {"task": "reservas-001", "model": MODELS, "mode": "fake"}
    data.update(form)
    response = client.post("/runs", data=data, follow_redirects=False)
    assert response.status_code == 303, response.text
    return response.headers["location"]


def stream(client: TestClient, run_url: str) -> list[tuple[str, dict[str, Any]]]:
    with client.stream("GET", run_url + "/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse_sse("".join(response.iter_text()))


def test_index_renders_form(client: TestClient) -> None:
    html = client.get("/").text
    assert "reservas-001" in html
    assert 'name="model"' in html
    assert "claude-haiku-5-5" in html
    assert "Sintético" in html
    assert "requiere ARENA_MODE=live" in html
    assert "htmx.org@2.0.4" in html
    assert "/static/arena.js" in html
    assert client.get("/static/arena.js").status_code == 200
    assert client.get("/static/arena.css").status_code == 200


def test_healthz(client: TestClient) -> None:
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["default_mode"] == "fake"
    assert body["live_enabled"] is False
    assert body["kill"] is False


def test_fake_run_streams_three_columns(client: TestClient) -> None:
    run_url = start_run(client)
    events = stream(client, run_url)
    steps = [d for e, d in events if e == "step"]
    done = [d for e, d in events if e == "done"]
    assert events[-1][0] == "done"
    assert len(done) == 1
    assert {d["column"] for d in steps} == {0, 1, 2}
    assert len(steps) == 12  # 4 pasos del guion por modelo
    first = steps[0]
    assert {"tokens_in", "tokens_out", "cost_usd", "ttft_ms", "latency_ms"} <= set(first["step"])
    assert 'class="step"' in first["html"]
    runs = done[0]["runs"]
    assert sorted(r["column"] for r in runs) == [0, 1, 2]
    assert all(r["status"] == "ok" and r["badge"] == "sintético" for r in runs)

    page = client.get(run_url).text
    assert page.count("badge-synthetic") == 3
    assert "sintético" in page
    assert 'data-done="1"' in page
    assert page.count('class="step"') == 12  # sin JS también se ven las filas

    # Traza guardada y su página.
    run_id = runs[0]["run_id"]
    trace = client.get(f"/traces/{run_id}")
    assert trace.status_code == 200
    assert "buscar_disponibilidad" in trace.text
    assert "sintético" in trace.text
    assert client.app.state.limits.active_runs == 0  # type: ignore[attr-defined]


def test_events_resume_after_id(client: TestClient) -> None:
    run_url = start_run(client)
    stream(client, run_url)
    with client.stream("GET", run_url + "/events", headers={"Last-Event-ID": "10"}) as response:
        events = parse_sse("".join(response.iter_text()))
    assert [e for e, _ in events] == ["step", "done"]


def test_htmx_post_uses_hx_redirect(client: TestClient) -> None:
    data = {"task": "reservas-001", "model": MODELS[:1], "mode": "fake"}
    ok = client.post("/runs", data=data, headers={"HX-Request": "true"})
    assert ok.status_code == 200
    assert ok.headers["HX-Redirect"].startswith("/runs/")
    bad = client.post("/runs", data={**data, "model": []}, headers={"HX-Request": "true"})
    assert bad.status_code == 400
    assert 'role="alert"' in bad.text
    assert "<html" not in bad.text


def test_rejects_long_prompt(client: TestClient) -> None:
    response = client.post("/runs", data={"task": "reservas-001", "model": MODELS, "prompt": "x" * 2001})
    assert response.status_code == 400
    assert "2000" in response.text


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({"task": "no-existe"}, "elige una tarea"),
        ({"model": [*MODELS, "claude-sonnet-5-5"]}, "máximo 3"),
        ({"model": ["claude-haiku-5-5", "claude-haiku-5-5"]}, "no repitas"),
        ({"model": ["gpt-x"]}, "modelo desconocido"),
        ({"mode": "turbo"}, "modo desconocido"),
    ],
)
def test_rejects_invalid_form(client: TestClient, form: dict[str, Any], message: str) -> None:
    data: dict[str, Any] = {"task": "reservas-001", "model": MODELS, "mode": "fake", **form}
    response = client.post("/runs", data=data)
    assert response.status_code == 400
    assert message in response.text


def test_rejects_expensive_model_in_live(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_MODE", "live")
    with TestClient(build(tmp_path, prices)) as c:
        response = c.post("/runs", data={"task": "reservas-001", "model": ["claude-opus-5-5"], "mode": "live"})
    assert response.status_code == 400
    assert "solo se permiten modelos baratos" in response.text


def test_live_over_daily_cap_falls_back(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_MODE", "live")
    ledger = SpendLedger(tmp_path / "spend.json")
    ledger.add(0.30)
    limits = Limits(LimitsConfig(), ledger)
    with TestClient(build(tmp_path, prices, limits=limits)) as c:
        run_url = start_run(c, model=MODELS[:1], mode="live")
        events = stream(c, run_url)
        page = c.get(run_url).text
    assert events[-1][1]["runs"][0]["badge"] == "sintético"
    assert "tope diario" in page


def test_too_many_concurrent_runs(client: TestClient) -> None:
    limits: Limits = client.app.state.limits  # type: ignore[attr-defined]
    limits.acquire()
    limits.acquire()
    response = client.post("/runs", data={"task": "reservas-001", "model": MODELS, "mode": "fake"})
    assert response.status_code == 429
    assert "corridas en curso" in response.text


def test_rate_limit_per_ip(tmp_path: Path, prices: PriceTable) -> None:
    limits = Limits(LimitsConfig(per_ip_per_minute=1), SpendLedger(tmp_path / "spend.json"))
    with TestClient(build(tmp_path, prices, limits=limits)) as c:
        start_run(c, model=MODELS[:1])
        response = c.post("/runs", data={"task": "reservas-001", "model": MODELS[:1], "mode": "fake"})
    assert response.status_code == 429


def test_kill_switch_forces_safe_mode(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_MODE", "live")
    monkeypatch.setenv("ARENA_KILL", "1")
    with TestClient(build(tmp_path, prices)) as c:
        assert "ARENA_KILL activo" in c.get("/").text
        run_url = start_run(c, model=MODELS[:2], mode="live")
        events = stream(c, run_url)
        assert c.get("/healthz").json()["kill"] is True
    assert all(r["badge"] == "sintético" for r in events[-1][1]["runs"])


def _record_cassette(path: Path, prices: PriceTable) -> None:
    task = load_task(SMOKE / "reservas-001.yaml")
    cassette = Cassette()
    provider = RecordingProvider(ScriptedProvider(reservas_demo_script(), name="claude"), cassette)
    asyncio.run(run_agent(provider, "claude-haiku-5-5", task, prices))
    cassette.save(path)


def test_replay_is_default_with_cassette_and_labeled(tmp_path: Path, prices: PriceTable) -> None:
    tape = tmp_path / "tape.json"
    _record_cassette(tape, prices)
    with TestClient(build(tmp_path, prices, cassette_path=tape)) as c:
        assert c.get("/healthz").json()["default_mode"] == "replay"
        form = c.get("/").text  # el formulario propone lo grabado, no modelos pagos sin correr
        assert 'value="claude-haiku-5-5"' in form
        assert "gemini-3.5-flash-lite" not in form.split('class="models"')[1].split("</fieldset>")[0]
        run_url = start_run(c, model=["claude-haiku-5-5"], mode="replay")
        events = stream(c, run_url)
        run = events[-1][1]["runs"][0]
        assert run["status"] == "ok"
        assert run["badge"] == "replay de sintético"
        assert "replay de sintético" in c.get(f"/traces/{run['run_id']}").text
        assert run["latency_label"] == "total grabado"  # no el reloj acelerado del replay
        assert "total grabado" in run["html"]


def test_unknown_session_and_trace(client: TestClient) -> None:
    assert client.get("/runs/" + "0" * 32).status_code == 404
    assert client.get("/runs/" + "0" * 32 + "/events").status_code == 404
    assert client.get("/traces/nada").status_code == 404
    assert client.get("/traces/..%2Fx").status_code == 404


def test_leaderboard_empty(client: TestClient) -> None:
    html = client.get("/leaderboard").text
    assert "Todavía no hay resultados" in html


def test_leaderboard_populated(tmp_path: Path, prices: PriceTable) -> None:
    board = tmp_path / "leaderboard.json"
    rows = [
        {"model": "claude-haiku-5-5", "source": "live:claude:claude-haiku-5-5", "status": "pending", "score": None},
        {
            "model": "ollama/qwen3:4b",
            "source": "ollama:qwen3:4b",
            "status": "ok",
            "score": 0.71,
            "ci": [0.6, 0.8],
            "pass_rate": 0.75,
            "cost_usd": 0.0,
        },
    ]
    board.write_text(json.dumps({"generated_at": "2026-12-03", "rows": rows}), encoding="utf-8")
    with TestClient(build(tmp_path, prices, leaderboard_path=board)) as c:
        html = c.get("/leaderboard").text
    assert "pendiente de corrida real" in html
    assert "claude-haiku-5-5" in html
    assert "ollama:qwen3:4b" in html
    assert "[0.60, 0.80]" in html
    assert "75 %" in html
    parsed = load_leaderboard(board)
    assert parsed is not None
    assert parsed[0][0].pending
    assert parsed[1]["generated_at"] == "2026-12-03"


def test_suite_tasks_loaded_lazily(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    from arena.evals.models import EvalTask

    fake = types.ModuleType("arena.evals.suites")
    task = EvalTask(id="suite-001", suite="agente", system="s", prompt="p")
    fake.load_suites = lambda: [types.SimpleNamespace(name="agente", tasks=[task])]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "arena.evals.suites", fake)
    with TestClient(build(tmp_path, prices, include_suites=True)) as c:
        html = c.get("/").text
    assert "suite-001" in html
    assert "reservas-001" in html


def test_source_badges() -> None:
    assert source_badge("fake", "synthetic") == "sintético"
    assert source_badge("ollama", "ollama:qwen3:4b") == "ollama:qwen3:4b"
    assert source_badge("replay", "live:claude:claude-haiku-5-5") == "replay de live:claude:claude-haiku-5-5"
    assert source_badge("live", "live:gemini:gemini-3.5-flash-lite") == "live"


def test_web_command_parser() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    commands.register(sub)
    args = parser.parse_args(["web", "--port", "9000", "--cassette", "c.json", "--mode", "replay"])
    assert (args.host, args.port, args.store, args.cassette, args.mode) == (
        "127.0.0.1",
        9000,
        "runs",
        "c.json",
        "replay",
    )
    assert args.func is commands.cmd_web
    with pytest.raises(SystemExit):
        parser.parse_args(["web", "--mode", "turbo"])


def test_ace_page_states(tmp_path: Path) -> None:
    import json

    from fastapi.testclient import TestClient

    from arena.web.app import create_app

    empty = TestClient(create_app(store_dir=tmp_path / "s1", realtime=False))
    assert "Todavía no hay un antes/después" in empty.get("/ace").text

    ace = {
        "model_id": "ollama/qwen3:4b",
        "model_source": "ollama:qwen3:4b",
        "reflector_model": "ollama/qwen3:4b",
        "reflector_source": "ollama:qwen3:4b",
        "split": "test",
        "rules_evaluated": [
            {"id": "R1", "text": "Confirma el id con la tool.", "evidence": ["abc"], "status": "proposed"}
        ],
        "rules_status_note": "reglas propuestas, evaluadas antes de la aprobación humana",
        "before": {"mean_score": 0.4, "pass_rate": 0.25, "n_tasks": 8, "cost_usd": 0.0},
        "after": {"mean_score": 0.5, "pass_rate": 0.375, "n_tasks": 8, "cost_usd": 0.0},
        "delta_mean": 0.1,
        "delta_ci": [-0.05, 0.25],
        "conclusive": False,
        "fixed_tasks": ["rag-002"],
        "broken_tasks": [],
        "extra_prompt_tokens": 120,
    }
    path = tmp_path / "ace.json"
    path.write_text(json.dumps(ace), encoding="utf-8")
    page = TestClient(create_app(store_dir=tmp_path / "s2", ace_path=path, realtime=False)).get("/ace").text
    assert "no concluyente" in page
    assert "antes de la aprobación humana" in page
    assert "Confirma el id con la tool." in page

"""``arena demo export``: layout y formas del CONTRATO-DEMO, honestidad, rutas seguras, determinismo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import arena
from arena.agent.tasks import AgentTask
from arena.demo.export import ExportError, export_demo
from arena.evals.models import JudgeAgreement
from arena.learn.models import AceReport, Rule, SplitSummary
from arena.providers.pricing import PriceTable
from tests.test_leaderboard import FINALS, LLAMA, QWEN, STAMP, SYNTH, make_eval, write_eval_dir

PAID = ("claude-haiku-5-5", "claude-sonnet-5-5", "gemini-3.5-flash-lite", "deepseek-v4.1-flash-maas")
TASKS = {t: AgentTask(id=t, system="Eres un agente.", prompt=f"prompt de {t}") for t in ("t1", "t2", "t3")}
TRACE_KEYS = {"id", "title", "source", "input", "steps", "output", "metrics"}
STEP_KEYS = {
    "type",
    "provider",
    "model",
    "started_ms",
    "duration_ms",
    "tokens_in",
    "tokens_out",
    "cost_usd_estimated",
    "price_source",
    "content",
    "data",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_dir(tmp_path: Path, models: dict[str, list[float]] | None = None, **kw: Any) -> Path:
    report, runs = make_eval(models or FINALS, **kw)
    return write_eval_dir(tmp_path / str(kw.get("eval_id", "ev")), report, runs)


def _export(tmp_path: Path, prices: PriceTable, **kw: Any) -> tuple[Path, dict[str, Any]]:
    out = tmp_path / "demo" / "export"
    manifest = export_demo(_eval_dir(tmp_path), out, prices, tasks=TASKS, generated_at=STAMP, **kw)
    return out, _load(manifest)


def test_layout_and_manifest(tmp_path: Path, prices: PriceTable) -> None:
    out, manifest = _export(tmp_path, prices)
    assert manifest["project"] == "agent-arena"
    assert manifest["version"] == arena.__version__
    assert manifest["generated_at"] == STAMP
    assert manifest["repo_url"] == "https://github.com/danielyatacoblas/agent-arena"
    for name in ("manifest.json", "leaderboard.json", "ace.json", "judge_agreement.json"):
        assert (out / name).is_file()
    assert sorted(p.name for p in (out / "runs").iterdir()) == ["t1.json", "t2.json", "t3.json"]
    assert len(list((out / "traces").iterdir())) == 9  # 3 modelos medidos x 3 tareas
    kinds = [i["kind"] for i in manifest["items"]]
    assert kinds == ["leaderboard", "run", "run", "run", *["trace"] * 9, "ace", "judge_agreement"]
    for item in manifest["items"]:
        assert set(item) == {"id", "title", "kind", "path", "source"}
        assert (out / item["path"]).is_file()
        if item["kind"] == "trace":
            assert item["source"] == _load(out / item["path"])["source"]
    sources = {i["source"] for i in manifest["items"] if i["kind"] == "trace"}
    assert sources == {"ollama:qwen3:4b", "ollama:llama3.2:3b", "synthetic"}


def test_trace_shape_matches_contract(tmp_path: Path, prices: PriceTable) -> None:
    out, _ = _export(tmp_path, prices)
    trace = _load(out / "traces" / "ev-test-t1-ollama_qwen3_4b.json")
    assert set(trace) >= TRACE_KEYS
    assert trace["source"] == "ollama:qwen3:4b"
    assert trace["input"] == "prompt de t1"
    assert trace["output"] == f"respuesta de {QWEN}"
    assert [s["type"] for s in trace["steps"]] == ["llm", "tool_call", "tool_result", "llm"]
    for step in trace["steps"]:
        assert set(step) == STEP_KEYS
    llm, call, result, last = trace["steps"]
    assert llm["provider"] == "ollama"
    assert llm["model"] == QWEN
    assert llm["started_ms"] == 0
    assert last["started_ms"] == 1200
    assert llm["duration_ms"] == 1000
    assert llm["tokens_in"] == 1200  # entrada + caché leída + caché escrita
    assert llm["tokens_out"] == 500
    assert llm["cost_usd_estimated"] == 0.0
    assert llm["price_source"] is None
    assert llm["content"] == "busco la reserva"
    assert llm["data"]["finish_reason"] == "tool_use"
    assert llm["data"]["ttft_ms"] == pytest.approx(250.0)
    assert llm["data"]["tokens_reasoning"] == 50
    per_step = (1000 * 0.10 + 200 * 0.01 + 500 * 0.50) / 1_000_000
    assert llm["data"]["cost_usd_equivalent_reference"] == pytest.approx(per_step)
    assert llm["data"]["cost_reference_label"] == "estimación: si fuera claude-haiku-5-5"
    assert json.loads(call["content"]) == {"codigo": "R-1", "año": 2026}
    assert call["data"]["tool_name"] == "buscar_reserva"
    assert result["content"] == '{"estado": "confirmada"}'
    assert result["data"]["is_error"] is False
    metrics = trace["metrics"]
    assert metrics["latency_ms"] == pytest.approx(2500.0)
    assert metrics["ttft_ms"] == pytest.approx(250.0)
    assert metrics["tokens_total"] == 2 * (1200 + 500)
    assert metrics["cost_usd_estimated"] == 0.0
    assert metrics["cost_usd_equivalent_reference"] == pytest.approx(2 * per_step)


def test_runs_file_compares_models_and_lists_pending(tmp_path: Path, prices: PriceTable) -> None:
    out, _ = _export(tmp_path, prices)
    run = _load(out / "runs" / "t2.json")
    assert run["task_id"] == "t2"
    assert run["suite"] == "extraccion"
    assert run["split"] == "test"
    assert run["prompt"] == "prompt de t2"
    assert run["title"]
    assert [m["model_id"] for m in run["models"]] == [QWEN, LLAMA, SYNTH]  # orden del ranking
    first = run["models"][0]
    assert {"model_id", "source", "status", "score", "passed", "trace_path", "metrics"} <= set(first)
    assert first["score"] == pytest.approx(0.8)
    assert first["passed"] is True
    assert (out / first["trace_path"]).is_file()
    assert first["metrics"]["cost_usd_estimated"] == 0.0
    assert [p["model_id"] for p in run["pending"]] == list(PAID)
    for pending in run["pending"]:
        assert pending["status"] == "pending_real_run"
        assert "pendiente de corrida real" in pending["note"]


def test_paid_model_with_synthetic_data_is_not_exported_as_result(tmp_path: Path, prices: PriceTable) -> None:
    models = {QWEN: FINALS[QWEN], "claude-haiku-5-5": [1.0, 1.0, 1.0]}
    root = _eval_dir(tmp_path, models, sources={"claude-haiku-5-5": "synthetic"})
    out = tmp_path / "out"
    manifest = _load(export_demo(root, out, prices, tasks=TASKS, generated_at=STAMP))
    lb = _load(out / "leaderboard.json")
    for row in lb["rows"]:
        if row["model_id"].startswith(("claude", "gemini", "deepseek")):
            assert row["status"] == "pending_real_run"
            assert row["mean_score"] is None
    run = _load(out / "runs" / "t1.json")
    assert [m["model_id"] for m in run["models"]] == [QWEN]
    assert "claude-haiku-5-5" in [p["model_id"] for p in run["pending"]]
    assert all("claude" not in i["path"] for i in manifest["items"])
    assert len(list((out / "traces").iterdir())) == 3


def test_ace_and_agreement_pending_by_default(tmp_path: Path, prices: PriceTable) -> None:
    out, manifest = _export(tmp_path, prices)
    ace = _load(out / "ace.json")
    assert ace["status"] == "pending"
    assert ace["reason"]
    agreement = JudgeAgreement.model_validate(_load(out / "judge_agreement.json"))
    assert agreement.status == "pending_labels"
    assert agreement.kappa is None
    assert agreement.n_labels == 0
    assert agreement.judge_models == [QWEN]
    items = {i["kind"]: i for i in manifest["items"]}
    assert items["ace"]["source"] == "pending"
    assert items["judge_agreement"]["source"] == "pending"


def test_ace_and_agreement_files_are_copied(tmp_path: Path, prices: PriceTable) -> None:
    summary = SplitSummary(mean_score=0.5, pass_rate=0.5, n_tasks=3, cost_usd=0.0)
    ace = AceReport(
        model_id=QWEN,
        model_source="ollama:qwen3:4b",
        reflector_model=QWEN,
        reflector_source="ollama:qwen3:4b",
        rules_evaluated=[Rule(id="r1", text="Confirma el código.", proposed_by=QWEN, created_at=STAMP)],
        rules_status_note="reglas propuestas, sin aprobación humana todavía",
        before=summary,
        after=summary.model_copy(update={"mean_score": 0.7}),
        delta_mean=0.2,
        delta_ci=[-0.1, 0.5],
        conclusive=False,
        fixed_tasks=["t1"],
        broken_tasks=[],
        extra_prompt_tokens=12,
        extra_cost_usd=0.0,
        eval_id_before="ev-base",
        eval_id_after="ev-ace",
    )
    agreement = JudgeAgreement(status="ok", eval_id="ev-test", judge_models=[QWEN], n_labels=20, kappa=0.7)
    ace_path = tmp_path / "ace.json"
    agreement_path = tmp_path / "agreement.json"
    ace_path.write_text(ace.model_dump_json(), encoding="utf-8")
    agreement_path.write_text(agreement.model_dump_json(), encoding="utf-8")
    out, manifest = _export(tmp_path, prices, ace_path=ace_path, agreement_path=agreement_path)
    assert AceReport.model_validate(_load(out / "ace.json")) == ace
    assert JudgeAgreement.model_validate(_load(out / "judge_agreement.json")) == agreement
    items = {i["kind"]: i for i in manifest["items"]}
    assert items["ace"]["source"] == "ollama:qwen3:4b"


def test_variants_from_extra_eval(tmp_path: Path, prices: PriceTable) -> None:
    base = _eval_dir(tmp_path, {QWEN: [0.5, 0.6, 0.4]}, eval_id="ev-base")
    ace = _eval_dir(tmp_path, {QWEN: [0.9, 0.8, 0.7]}, eval_id="ev-ace", playbook=["r1"])
    out = tmp_path / "out"
    export_demo(base, out, prices, extra_eval_dirs=[ace], tasks=TASKS, generated_at=STAMP)
    run = _load(out / "runs" / "t1.json")
    assert [m["candidate_id"] for m in run["models"]] == [f"{QWEN} + reglas ACE (1)", QWEN]
    assert [m["eval_id"] for m in run["models"]] == ["ev-ace", "ev-base"]
    assert len(list((out / "traces").iterdir())) == 6


def test_deterministic_output(tmp_path: Path, prices: PriceTable) -> None:
    root = _eval_dir(tmp_path)

    def snapshot(out: Path) -> dict[str, bytes]:
        export_demo(root, out, prices, tasks=TASKS, generated_at=STAMP)
        return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*.json"))}

    assert snapshot(tmp_path / "a") == snapshot(tmp_path / "b")


def test_missing_prompt_is_flagged_not_invented(tmp_path: Path, prices: PriceTable) -> None:
    out = tmp_path / "out"
    export_demo(_eval_dir(tmp_path), out, prices, tasks={}, generated_at=STAMP)
    run = _load(out / "runs" / "t1.json")
    assert run["prompt"] == ""
    assert "no disponible" in run["prompt_note"]
    trace = _load(next((out / "traces").iterdir()))
    assert trace["input"] == ""
    assert "no disponible" in trace["input_note"]


def test_clears_only_previous_export_files(tmp_path: Path, prices: PriceTable) -> None:
    out = tmp_path / "out"
    (out / "traces").mkdir(parents=True)
    (out / "traces" / "viejo.json").write_text("{}", encoding="utf-8")
    (out / "README.md").write_text("mío", encoding="utf-8")
    (out / "traces" / "notas.txt").write_text("mío", encoding="utf-8")
    export_demo(_eval_dir(tmp_path), out, prices, tasks=TASKS, generated_at=STAMP)
    assert not (out / "traces" / "viejo.json").exists()
    assert (out / "README.md").read_text(encoding="utf-8") == "mío"
    assert (out / "traces" / "notas.txt").exists()


def test_path_safety(tmp_path: Path, prices: PriceTable) -> None:
    report, runs = make_eval({QWEN: FINALS[QWEN]})
    evil = "../../fuera"
    report.scores[0].run_id = evil
    runs[evil] = runs.pop("ev-test-t1-" + QWEN).model_copy(update={"run_id": evil})
    root = write_eval_dir(tmp_path / "ev", report, runs)
    out = tmp_path / "nested" / "out"
    export_demo(root, out, prices, tasks=TASKS, generated_at=STAMP)
    assert (out / "traces" / "fuera.json").is_file()
    assert not (tmp_path / "fuera.json").exists()
    written = [p.resolve() for p in tmp_path.rglob("*.json") if "nested" in p.parts]
    assert all(p.is_relative_to(out.resolve()) for p in written)
    with pytest.raises(ExportError, match="evaluación"):
        export_demo(root, root, prices, tasks=TASKS)
    file_out = tmp_path / "archivo"
    file_out.write_text("x", encoding="utf-8")
    with pytest.raises(ExportError, match="no es una carpeta"):
        export_demo(root, file_out, prices, tasks=TASKS)


def test_cli_demo_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from arena.cli import main

    root = _eval_dir(tmp_path)
    out = tmp_path / "demo" / "export"
    assert main(["demo", "export", "--eval", str(root), "--out", str(out)]) == 0
    assert (out / "manifest.json").is_file()
    assert "demo exportada" in capsys.readouterr().out
    assert main(["demo", "export", "--eval", str(root), "--out", str(root)]) == 2

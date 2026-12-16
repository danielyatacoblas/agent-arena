"""Leaderboard: ranking, IC, filas pendientes honestas, costo equivalente, exportes y verify."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from arena.evals.models import EvalManifest, EvalReport, TaskScore
from arena.evals.stats import bootstrap_ci
from arena.leaderboard import verify as verify_mod
from arena.leaderboard.build import (
    DEFAULT_PENDING,
    PENDING_NOTE,
    build_leaderboard,
    comparable_dict,
    merge_leaderboards,
    quantile,
)
from arena.leaderboard.export import parse_formats, to_csv, to_html, to_json, to_markdown, write_all
from arena.leaderboard.verify import compare, verify
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunTrace, StepTrace, ToolCallTrace
from arena.trace.store import TraceStore

QWEN = "ollama/qwen3:4b"
LLAMA = "ollama/llama3.2:3b"
SYNTH = "fake-synth"
STAMP = "2026-12-03T00:00:00Z"

SOURCES = {QWEN: "ollama:qwen3:4b", LLAMA: "ollama:llama3.2:3b", SYNTH: "synthetic"}
PROVIDERS = {QWEN: "ollama", LLAMA: "ollama", SYNTH: "fake"}
TASKS = [("t1", "agente"), ("t2", "extraccion"), ("t3", "agente")]
# Puntajes finales por modelo y tarea: qwen gana, llama segundo, sintético último.
FINALS = {
    QWEN: [1.0, 0.8, 0.9],
    LLAMA: [0.6, 0.9, 0.3],
    SYNTH: [0.2, 0.4, 0.1],
}
# Tokens por paso (2 pasos por corrida): entrada, caché leída, caché escrita, salida.
STEP_TOKENS = (1000, 200, 0, 500)


def make_run(
    run_id: str,
    task_id: str,
    model: str,
    *,
    provider: str | None = None,
    source: str | None = None,
    started: float = 100.0,
    cost_per_step: float | None = 0.0,
) -> RunTrace:
    provider = provider or PROVIDERS.get(model, "claude")
    source = source or SOURCES.get(model, "synthetic")
    tin, cr, cw, tout = STEP_TOKENS

    def step(i: int, t0: float, text: str, calls: list[ToolCallTrace]) -> StepTrace:
        return StepTrace(
            run_id=run_id,
            step=i,
            provider=provider,
            model_id=model,
            source=source,
            t_start=t0,
            t_first_token=t0 + 0.25,
            t_end=t0 + 1.0,
            tokens_in=tin,
            cache_read=cr,
            cache_write=cw,
            tokens_out=tout,
            tokens_reasoning=50,
            cost_usd=cost_per_step,
            price_verified=True,
            finish_reason="tool_use" if calls else "stop",
            tool_calls=calls,
            request_hash=f"h{i}",
            text=text,
        )

    call = ToolCallTrace(
        call_id="c1",
        tool_name="buscar_reserva",
        tool_args={"codigo": "R-1", "año": 2026},
        tool_result='{"estado": "confirmada"}',
        tool_result_hash="abc",
    )
    return RunTrace(
        run_id=run_id,
        task_id=task_id,
        provider=provider,
        model_id=model,
        source=source,
        started_at=started,
        ended_at=started + 2.5,
        status="ok",
        final_text=f"respuesta de {model}",
        steps=[step(0, started, "busco la reserva", [call]), step(1, started + 1.2, "listo", [])],
    )


def make_eval(
    models: Mapping[str, Sequence[float]] = FINALS,
    *,
    sources: Mapping[str, str] | None = None,
    eval_id: str = "ev-test",
    playbook: Sequence[str] = (),
    latency: float = 2500.0,
) -> tuple[EvalReport, dict[str, RunTrace]]:
    srcs = {m: (sources or {}).get(m) or SOURCES.get(m, "synthetic") for m in models}
    scores: list[TaskScore] = []
    runs: dict[str, RunTrace] = {}
    for model, finals in models.items():
        for (task_id, suite), final in zip(TASKS, finals, strict=True):
            run_id = f"{eval_id}-{task_id}-{model}"
            is_ollama = model.startswith("ollama/")
            run = make_run(run_id, task_id, model, source=srcs[model], cost_per_step=0.0 if is_ollama else 0.001)
            runs[run_id] = run
            scores.append(
                TaskScore(
                    task_id=task_id,
                    suite=suite,
                    split="test",
                    model_id=model,
                    source=srcs[model],
                    run_id=run_id,
                    run_status="ok",
                    check_score=final,
                    final_score=final,
                    passed=final >= 0.7,
                    cost_usd=run.cost_usd,
                    latency_ms=latency,
                    ttft_ms=250.0,
                    tokens_out=1000,
                    output_chars=40,
                )
            )
    manifest = EvalManifest(
        eval_id=eval_id,
        created_at="2026-12-03T10:00:00Z",
        arena_version="0.1.0",
        mode="ollama",
        suites={"agente": "h-agente", "extraccion": "h-extr"},
        task_ids=[t for t, _ in TASKS],
        models=list(models),
        sources=srcs,
        judges={m: QWEN for m in models},
        weights={"checks": 0.7, "judge": 0.3},
        pass_threshold=0.7,
        seed=7,
        pricing_checked="2026-12-03",
        playbook=list(playbook),
    )
    return EvalReport(manifest=manifest, scores=scores), runs


def write_eval_dir(root: Path, report: EvalReport, runs: Mapping[str, RunTrace]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(report.model_dump_json(), encoding="utf-8")
    store = TraceStore(root)
    for run in runs.values():
        store.save(run)
    return root


# --- build -----------------------------------------------------------------------------


def test_ranking_metrics_and_ci(prices: PriceTable) -> None:
    report, runs = make_eval()
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    measured = [r for r in lb.rows if r.status == "measured"]
    assert [r.model_id for r in measured] == [QWEN, LLAMA, SYNTH]
    top = measured[0]
    assert top.n_tasks == 3
    assert top.mean_score == pytest.approx(0.9)
    assert top.pass_rate == pytest.approx(1.0)
    assert top.by_suite == {"agente": pytest.approx(0.95), "extraccion": pytest.approx(0.8)}
    ci = bootstrap_ci(FINALS[QWEN], resamples=2000, seed=7)
    assert top.score_ci == [pytest.approx(ci.low, abs=1e-6), pytest.approx(ci.high, abs=1e-6)]
    assert top.score_ci is not None
    assert top.mean_score is not None
    assert top.score_ci[0] <= top.mean_score <= top.score_ci[1]
    assert top.judge_model == QWEN
    assert top.latency_ms_p50 == pytest.approx(2500.0)
    assert top.ttft_ms_p50 == pytest.approx(250.0)
    assert lb.rows[1].pass_rate == pytest.approx(1 / 3, abs=1e-6)
    # Determinista: misma entrada, mismo leaderboard.
    assert comparable_dict(lb) == comparable_dict(build_leaderboard(report, runs, prices, generated_at="otro"))


def test_comparable_dict_drops_generated_at(prices: PriceTable) -> None:
    report, runs = make_eval()
    data = comparable_dict(build_leaderboard(report, runs, prices))
    assert "generated_at" not in data
    assert data["eval_id"] == "ev-test"


def test_pending_rows_have_null_metrics(prices: PriceTable) -> None:
    report, runs = make_eval()
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    pending = [r for r in lb.rows if r.status == "pending_real_run"]
    assert [r.model_id for r in pending] == list(DEFAULT_PENDING)
    metric_fields = [
        "n_tasks",
        "mean_score",
        "score_ci",
        "pass_rate",
        "by_suite",
        "cost_usd_total",
        "cost_per_success",
        "cost_usd_equivalent_reference",
        "latency_ms_p50",
        "latency_ms_p90",
        "ttft_ms_p50",
        "judge_model",
        "source",
        "eval_id",
    ]
    for row in pending:
        assert all(getattr(row, f) is None for f in metric_fields), row
        assert row.note == PENDING_NOTE
    assert lb.rows[-1].status == "pending_real_run"  # pendientes siempre al final
    assert any("pendiente de corrida real" in n for n in lb.notes)


def test_paid_model_never_measured_without_live_source(prices: PriceTable) -> None:
    models = {QWEN: FINALS[QWEN], "claude-haiku-5-5": [1.0, 1.0, 1.0], "gemini-3.5-flash-lite": [1.0, 1.0, 1.0]}
    report, runs = make_eval(models, sources={"claude-haiku-5-5": "synthetic", "gemini-3.5-flash-lite": "ollama:x"})
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    for row in lb.rows:
        if row.provider in ("claude", "gemini", "deepseek-vertex"):
            assert row.status == "pending_real_run"
            assert row.mean_score is None
            assert row.source is None
    haiku = [r for r in lb.rows if r.model_id == "claude-haiku-5-5"]
    assert len(haiku) == 1
    assert "synthetic" in haiku[0].note
    assert lb.rows[0].model_id == QWEN  # el 1.0 sintético de Claude no entra al ranking


def test_live_paid_model_is_measured_and_leaves_pending(prices: PriceTable) -> None:
    models = {QWEN: FINALS[QWEN], "claude-haiku-5-5": [0.9, 0.9, 0.9]}
    report, runs = make_eval(models, sources={"claude-haiku-5-5": "live:claude:claude-haiku-5-5"})
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    haiku = [r for r in lb.rows if r.model_id == "claude-haiku-5-5"]
    assert len(haiku) == 1
    assert haiku[0].status == "measured"
    assert haiku[0].cost_usd_total == pytest.approx(0.006)  # 3 corridas x 2 pasos x 0.001
    assert haiku[0].cost_per_success == pytest.approx(0.002)
    assert "claude-haiku-5-5" in lb.price_sources


def test_reference_cost_estimate_math(prices: PriceTable) -> None:
    report, runs = make_eval()
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    qwen = next(r for r in lb.rows if r.model_id == QWEN)
    tin, cr, cw, tout = STEP_TOKENS
    # Haiku 5.5: 0.10 entrada, 0.01 caché leída, 0.125 caché escrita, 0.50 salida (USD / 1M).
    per_step = (tin * 0.10 + cr * 0.01 + cw * 0.125 + tout * 0.50) / 1_000_000
    assert qwen.cost_usd_equivalent_reference == pytest.approx(per_step * 2 * 3)
    assert qwen.cost_usd_total == 0.0  # Ollama local: costo real 0
    assert qwen.cost_per_success == 0.0
    assert "estimación" in lb.reference_label
    assert "claude-haiku-5-5" in lb.reference_label
    assert lb.price_sources["claude-haiku-5-5"].url.startswith("https://")


def test_reference_cost_none_without_traces(prices: PriceTable) -> None:
    report, _runs = make_eval()
    lb = build_leaderboard(report, {}, prices, generated_at=STAMP)
    qwen = next(r for r in lb.rows if r.model_id == QWEN)
    assert qwen.cost_usd_equivalent_reference is None
    assert "faltan trazas" in qwen.note


def test_quantile_linear() -> None:
    assert quantile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert quantile([10.0], 0.9) == 10.0
    assert quantile([0, 10], 0.9) == pytest.approx(9.0)
    with pytest.raises(ValueError, match="vacía"):
        quantile([], 0.5)


def test_variant_candidate_ids_and_merge(prices: PriceTable) -> None:
    base, base_runs = make_eval({QWEN: [0.5, 0.6, 0.4]}, eval_id="ev-base")
    ace, ace_runs = make_eval({QWEN: [0.9, 0.8, 0.7]}, eval_id="ev-ace", playbook=["regla 1", "regla 2"])
    lb_base = build_leaderboard(base, base_runs, prices, generated_at=STAMP)
    lb_ace = build_leaderboard(ace, ace_runs, prices, generated_at=STAMP)
    assert lb_ace.rows[0].candidate_id == f"{QWEN} + reglas ACE (2)"
    assert lb_ace.rows[0].config_label == "reglas ACE (2)"
    assert lb_base.rows[0].candidate_id == QWEN
    merged = merge_leaderboards(lb_base, lb_ace)
    measured = [r for r in merged.rows if r.status == "measured"]
    assert [r.candidate_id for r in measured] == [f"{QWEN} + reglas ACE (2)", QWEN]
    assert [r.eval_id for r in measured] == ["ev-ace", "ev-base"]
    assert len([r for r in merged.rows if r.status == "pending_real_run"]) == len(DEFAULT_PENDING)
    assert any("ev-ace" in n for n in merged.notes)
    with pytest.raises(ValueError, match="candidate_id repetido"):
        merge_leaderboards(lb_base, lb_base)
    explicit = build_leaderboard(ace, ace_runs, prices, config_label="playbook v1")
    assert explicit.rows[0].candidate_id == f"{QWEN} + playbook v1"


# --- exportes --------------------------------------------------------------------------


def test_exports_show_models_pending_and_estimates(prices: PriceTable) -> None:
    report, runs = make_eval()
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)

    data = json.loads(to_json(lb))
    assert data["rows"][0]["model_id"] == QWEN
    assert data["generated_at"] == STAMP

    rows = list(csv.DictReader(io.StringIO(to_csv(lb))))
    assert len(rows) == len(lb.rows)
    assert rows[0]["model_id"] == QWEN
    assert rows[0]["rank"] == "1"
    assert rows[-1]["rank"] == ""
    assert "pendiente" in rows[-1]["status"]
    assert rows[-1]["mean_score"] == ""

    md = to_markdown(lb)
    html = to_html(lb)
    for text in (md, html):
        for model in (QWEN, LLAMA, SYNTH, *DEFAULT_PENDING):
            assert model in text
        assert "pendiente de corrida real" in text
        assert "estimación" in text
        assert "ollama:qwen3:4b" in text
    assert html.startswith("<!DOCTYPE html>")
    assert "<style>" in html
    assert "<script" not in html
    assert "<link" not in html
    assert 'lang="es"' in html
    assert "IC 95%" in html
    assert "judge_agreement.json" in html


def test_html_escapes_text(prices: PriceTable) -> None:
    report, runs = make_eval({"<script>x</script>": [0.5, 0.5, 0.5]})
    html = to_html(build_leaderboard(report, runs, prices, generated_at=STAMP))
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html


def test_write_all_and_formats(tmp_path: Path, prices: PriceTable) -> None:
    report, runs = make_eval()
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    paths = write_all(lb, tmp_path / "out", "json,csv,md,html")
    assert sorted(p.name for p in paths) == [
        "leaderboard.csv",
        "leaderboard.html",
        "leaderboard.json",
        "leaderboard.md",
    ]
    assert all(p.read_text(encoding="utf-8") for p in paths)
    assert parse_formats("json, JSON ,md") == ["json", "md"]
    with pytest.raises(ValueError, match="no soportado"):
        parse_formats("json,pdf")


# --- verify ----------------------------------------------------------------------------


def test_compare_reports_paths_by_candidate() -> None:
    expected = {"rows": [{"candidate_id": "a", "mean_score": 0.5}, {"candidate_id": "b", "mean_score": 0.4}]}
    actual = {"rows": [{"candidate_id": "b", "mean_score": 0.4}, {"candidate_id": "a", "mean_score": 0.3}]}
    diffs = compare(expected, actual)
    assert any(d.startswith("rows: orden distinto") for d in diffs)
    assert any(d.startswith("rows[candidate=a].mean_score: esperado 0.5, obtenido 0.3") for d in diffs)
    assert compare({"x": 1.0}, {"x": 1.0 + 1e-12}) == []
    assert compare({"x": True}, {"x": 1}) != []
    assert compare({"manifest": {"created_at": "a"}}, {"manifest": {"created_at": "b"}}) == []
    assert (
        compare({"rows": [{"model_id": "a", "latency_ms_p50": 1}]}, {"rows": [{"model_id": "a", "latency_ms_p50": 9}]})
        == []
    )
    assert compare({"a": 1}, {"b": 1}) == ["a: falta en la reproducción", "b: sobra en la reproducción (1)"]


def _stored_eval(tmp_path: Path, prices: PriceTable) -> Path:
    report, runs = make_eval()
    root = write_eval_dir(tmp_path / "ev", report, runs)
    lb = build_leaderboard(report, runs, prices, generated_at=STAMP)
    (root / "leaderboard.json").write_text(to_json(lb), encoding="utf-8")
    (tmp_path / "tape.json").write_text("{}", encoding="utf-8")
    return root


def test_verify_ok_when_replay_matches(tmp_path: Path, prices: PriceTable) -> None:
    root = _stored_eval(tmp_path, prices)
    calls: list[str] = []

    def rerun(
        manifest: EvalManifest, cassette: Path, _p: PriceTable, store: Path
    ) -> tuple[EvalReport, Mapping[str, RunTrace]]:
        calls.append(manifest.eval_id)
        assert store.is_dir()
        # El replay cambia modo, fecha, cassette y la latencia de reloj: no son diferencias.
        report, runs = make_eval(latency=10.0)
        changes = {"mode": "replay", "created_at": "2026-12-04T00:00:00Z", "cassette": str(cassette)}
        report.manifest = report.manifest.model_copy(update=changes)
        return report, runs

    result = verify(root, tmp_path / "tape.json", prices, rerun=rerun)
    assert result.ok, result.differences
    assert calls == ["ev-test"]


def test_verify_lists_differences(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _stored_eval(tmp_path, prices)

    def rerun(_m: EvalManifest, _c: Path, _p: PriceTable, _s: Path) -> tuple[EvalReport, Mapping[str, RunTrace]]:
        changed = dict(FINALS)
        changed[LLAMA] = [0.6, 0.9, 0.0]
        report, runs = make_eval(changed)
        report.manifest.suites["agente"] = "otro-hash"
        return report, runs

    monkeypatch.setattr(verify_mod, "_rerun_replay", rerun)
    result = verify(root, tmp_path / "tape.json", prices)
    assert not result.ok
    assert any(d.startswith(f"rows[candidate={LLAMA}].mean_score") for d in result.differences)
    assert any(d.startswith("manifest.suites.agente: la suite cambió") for d in result.differences)


def test_verify_requires_leaderboard_and_cassette(tmp_path: Path, prices: PriceTable) -> None:
    report, runs = make_eval()
    root = write_eval_dir(tmp_path / "ev", report, runs)
    result = verify(root, tmp_path / "tape.json", prices)
    assert not result.ok
    assert "leaderboard.json" in result.differences[0]
    (root / "leaderboard.json").write_text(to_json(build_leaderboard(report, runs, prices)), encoding="utf-8")
    result = verify(root, tmp_path / "no-existe.json", prices)
    assert not result.ok
    assert "cassette" in result.differences[0]


# --- CLI -------------------------------------------------------------------------------


def test_cli_leaderboard_writes_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from arena.cli import main

    report, runs = make_eval()
    root = write_eval_dir(tmp_path / "ev", report, runs)
    out = tmp_path / "lb"
    assert main(["leaderboard", "--eval", str(root), "--out", str(out), "--formats", "json,html"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["leaderboard.html", "leaderboard.json"]
    assert "3 candidatos medidos" in capsys.readouterr().out
    assert main(["leaderboard", "--eval", str(root), "--formats", "xml"]) == 2


def test_cli_verify_exit_codes(tmp_path: Path, prices: PriceTable, monkeypatch: pytest.MonkeyPatch) -> None:
    from arena.cli import main

    root = _stored_eval(tmp_path, prices)
    monkeypatch.setattr(verify_mod, "_rerun_replay", lambda *_a: make_eval())  # pyright: ignore[reportUnknownLambdaType]
    assert main(["verify", "--eval", str(root), "--cassette", str(tmp_path / "tape.json")]) == 0


def test_cli_build_parser_registers_commands() -> None:
    from arena.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["leaderboard", "--eval", "x"])
    assert args.formats == "json,csv,md,html"
    args = parser.parse_args(["verify", "--eval", "x", "--cassette", "c.json"])
    assert args.cassette == "c.json"
    args = parser.parse_args(["demo", "export", "--eval", "x"])
    assert args.out == "demo/export"
    assert args.demo_command == "export"


def test_compare_ignores_the_version_that_recorded() -> None:
    """Una versión nueva debe poder verificar lo grabado por una anterior."""
    old = {"manifest": {"arena_version": "0.1.0", "seed": 0}}
    new = {"manifest": {"arena_version": "0.1.1", "seed": 0}}
    assert compare(old, new) == []
    assert compare(old, {"manifest": {"arena_version": "0.1.1", "seed": 1}}) != []

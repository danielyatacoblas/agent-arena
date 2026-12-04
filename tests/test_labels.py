"""Etiquetado a ciegas: muestreo determinista y estratificado; nunca se muestra el puntaje del juez."""

from __future__ import annotations

from pathlib import Path

from arena.evals.labels import LabelStore, label_interactive, sample_for_labeling
from arena.evals.models import EvalManifest, EvalReport, EvalTask, HumanLabel, JudgeVerdict, TaskScore
from arena.trace.schema import RunTrace

SECRET_REASON = "RAZON-SECRETA-DEL-JUEZ"


def _score(task_id: str, model: str, suite: str, judged: bool) -> TaskScore:
    judge = (
        JudgeVerdict(
            judge_model="gemini-3.5-flash-lite", judge_source="synthetic", raw_score=4, score=0.75, reason=SECRET_REASON
        )
        if judged
        else None
    )
    return TaskScore(
        task_id=task_id,
        suite=suite,
        split="dev",
        model_id=model,
        source="synthetic",
        run_id=f"r-{task_id}-{model}",
        run_status="ok",
        judge=judge,
        final_score=0.9137,
        passed=True,
        cost_usd=None,
        latency_ms=1.0,
        ttft_ms=None,
        tokens_out=1,
        output_chars=5,
    )


def _report() -> EvalReport:
    scores = [
        _score(f"{suite}-{i}", model, suite, judged=i < 2)
        for suite in ("agente", "rag")
        for model in ("m1", "m2")
        for i in range(5)
    ]
    manifest = EvalManifest(
        eval_id="ev",
        created_at="2026-12-04T00:00:00+00:00",
        arena_version="0.1.0",
        mode="fake",
        suites={"agente": "h", "rag": "h"},
        task_ids=sorted({s.task_id for s in scores}),
        models=["m1", "m2"],
        sources={},
        judges={},
        weights={"checks": 0.7, "judge": 0.3},
        pass_threshold=0.7,
        seed=0,
        pricing_checked="",
    )
    return EvalReport(manifest=manifest, scores=scores)


def _runs(report: EvalReport) -> dict[str, RunTrace]:
    return {
        s.run_id: RunTrace(
            run_id=s.run_id,
            task_id=s.task_id,
            provider="synthetic",
            model_id=s.model_id,
            source="synthetic",
            started_at=0.0,
            ended_at=1.0,
            status="ok",
            final_text=f"respuesta de {s.model_id} a {s.task_id}",
        )
        for s in report.scores
    }


def test_store_roundtrip(tmp_path: Path) -> None:
    store = LabelStore(tmp_path / "sub" / "labels.jsonl")
    assert store.load() == []
    label = HumanLabel(eval_id="ev", task_id="t", model_id="m", run_id="r", label="pass", labeler="d", labeled_at="x")
    store.append(label)
    store.append(label.model_copy(update={"label": "fail"}))
    assert [lb.label for lb in store.load()] == ["pass", "fail"]
    assert store.labeled_keys("ev") == {("t", "m")}
    assert store.labeled_keys("otra") == set()


def test_sampling_is_deterministic_stratified_and_judged_first() -> None:
    report = _report()
    a = sample_for_labeling(report, n=8, seed=3)
    b = sample_for_labeling(report, n=8, seed=3)
    assert [s.run_id for s in a] == [s.run_id for s in b]
    assert len(a) == 8
    # 4 estratos (suite x modelo) con 2 juzgadas cada uno: las 8 son juzgadas, 2 por estrato.
    assert all(s.judge is not None for s in a)
    strata = {(s.suite, s.model_id) for s in a}
    assert len(strata) == 4
    # Con n mayor que las juzgadas, siguen las no juzgadas.
    c = sample_for_labeling(report, n=12, seed=3)
    assert [s.judge is not None for s in c] == [True] * 8 + [False] * 4
    assert len({s.run_id for s in sample_for_labeling(report, n=100)}) == 20


def test_interactive_never_shows_judge_score(tmp_path: Path) -> None:
    report = _report()
    store = LabelStore(tmp_path / "labels.jsonl")
    answers = iter(["x", "p bien resuelta", "F", "s", "q"])
    printed: list[str] = []
    tasks = {s.task_id: EvalTask(id=s.task_id, system="s", prompt=f"PROMPT {s.task_id}") for s in report.scores}
    saved = label_interactive(
        report,
        _runs(report),
        store,
        "daniel",
        6,
        input_fn=lambda _prompt: next(answers),
        print_fn=printed.append,
        tasks_by_id=tasks,
    )
    assert saved == 2
    text = "\n".join(printed)
    assert SECRET_REASON not in text
    assert "0.75" not in text
    assert "0.9137" not in text
    assert "puntaje" not in text.lower()
    assert "Opción no válida." in text
    assert "PROMPT " in text
    assert "respuesta de" in text
    labels = store.load()
    assert [lb.label for lb in labels] == ["pass", "fail"]
    assert labels[0].note == "bien resuelta"
    assert labels[0].labeler == "daniel"

    # Segunda sesión: no repite lo ya etiquetado.
    first_keys = {(lb.task_id, lb.model_id) for lb in labels}
    shown: list[str] = []
    label_interactive(
        report, _runs(report), store, "daniel", 6, input_fn=lambda _p: "q", print_fn=shown.append, tasks_by_id=tasks
    )
    header = shown[1]
    assert not any(f"tarea {t} · suite" in header and f"modelo {m}" in header for t, m in first_keys)

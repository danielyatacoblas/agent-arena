"""Auditoría del juez: pendiente sin etiquetas, kappa con etiquetas, sesgos de posición y longitud."""

from __future__ import annotations

import pytest

from arena.evals.bias import judge_agreement
from arena.evals.models import (
    EvalManifest,
    EvalReport,
    HumanLabel,
    JudgeVerdict,
    Label,
    PairwiseVerdict,
    TaskScore,
)


def _score(task_id: str, model: str, raw: int | None, chars: int = 100) -> TaskScore:
    judge = (
        None
        if raw is None
        else JudgeVerdict(
            judge_model="gemini-3.5-flash-lite", judge_source="synthetic", raw_score=raw, score=(raw - 1) / 4, reason=""
        )
    )
    return TaskScore(
        task_id=task_id,
        suite="agente",
        split="dev",
        model_id=model,
        source="synthetic",
        run_id=f"r-{task_id}-{model}",
        run_status="ok",
        judge=judge,
        final_score=0.0 if judge is None else judge.score,
        passed=False,
        cost_usd=None,
        latency_ms=1.0,
        ttft_ms=None,
        tokens_out=1,
        output_chars=chars,
    )


def _report(scores: list[TaskScore], pairwise: list[PairwiseVerdict] | None = None, eval_id: str = "ev") -> EvalReport:
    manifest = EvalManifest(
        eval_id=eval_id,
        created_at="2026-12-04T00:00:00+00:00",
        arena_version="0.1.0",
        mode="fake",
        suites={"agente": "h"},
        task_ids=sorted({s.task_id for s in scores}),
        models=sorted({s.model_id for s in scores}),
        sources={},
        judges={"claude-haiku-5-5": "gemini-3.5-flash-lite"},
        weights={"checks": 0.7, "judge": 0.3},
        pass_threshold=0.7,
        seed=0,
        pricing_checked="2026-12-03",
    )
    return EvalReport(manifest=manifest, scores=scores, pairwise=pairwise or [])


def _label(task_id: str, label: Label, eval_id: str = "ev", model: str = "claude-haiku-5-5") -> HumanLabel:
    return HumanLabel(
        eval_id=eval_id,
        task_id=task_id,
        model_id=model,
        run_id="r",
        label=label,
        labeler="daniel",
        labeled_at="2026-12-04T00:00:00+00:00",
    )


def _pair(task_id: str, inconsistent: bool) -> PairwiseVerdict:
    return PairwiseVerdict(
        task_id=task_id,
        model_a="a",
        model_b="b",
        judge_model="j",
        seed=0,
        first_order="ab",
        winner_ab="a",
        winner_ba="b" if inconsistent else "a",
        final="tie" if inconsistent else "a",
        inconsistent=inconsistent,
    )


M = "claude-haiku-5-5"


def test_pending_without_labels() -> None:
    report = _report([_score("t1", M, 5), _score("t2", M, 1)], [_pair("t1", True), _pair("t2", False)])
    result = judge_agreement(report, [])
    assert result.status == "pending_labels"
    assert result.kappa is None
    assert result.reliable is None
    assert result.n_labels == 0
    assert result.judge_models == ["gemini-3.5-flash-lite"]
    assert any("faltan etiquetas" in n for n in result.notes)
    # Lo que no depende de etiquetas sí se mide.
    assert result.positional_inconsistency_rate == 0.5
    assert result.n_pairs == 2


def test_perfect_agreement_is_reliable() -> None:
    scores = [_score(f"t{i}", M, 5 if i % 2 else 1) for i in range(10)]
    labels = [_label(f"t{i}", "pass" if i % 2 else "fail") for i in range(10)]
    result = judge_agreement(_report(scores), labels, seed=1)
    assert result.status == "ok"
    assert result.kappa == pytest.approx(1.0)
    assert result.agreement_rate == 1.0
    assert result.reliable is True
    assert result.kappa_ci is not None
    assert len(result.kappa_ci) == 2
    assert result.n_labels == 10
    assert any("IC de kappa es ancho" in n for n in result.notes)


def test_disagreement_flags_unreliable_judge_and_ignores_other_evals() -> None:
    scores = [_score(f"t{i}", M, 5) for i in range(6)]
    labels = [_label(f"t{i}", "fail" if i < 3 else "pass") for i in range(6)]
    labels.append(_label("t0", "pass", eval_id="otra"))
    result = judge_agreement(_report(scores), labels)
    assert result.status == "ok"
    assert result.reliable is False
    assert result.agreement_rate == 0.5
    assert any("juez no confiable" in n for n in result.notes)
    assert any("otras evaluaciones" in n for n in result.notes)


def test_labels_without_judged_match_stay_pending() -> None:
    result = judge_agreement(_report([_score("t1", M, None)]), [_label("t1", "pass")])
    assert result.status == "pending_labels"
    assert any("ninguna coincide" in n for n in result.notes)


def test_length_correlation_and_self_preference() -> None:
    scores = [_score(f"t{i}", M, i + 1, chars=100 * (i + 1)) for i in range(5)]
    self_scores = [_score(f"t{i}", M, 5, chars=100 * (i + 1)) for i in range(5)]
    result = judge_agreement(_report(scores), [], self_pref_report=_report(self_scores))
    assert result.length_correlation == pytest.approx(1.0)
    assert any("sesgo de longitud" in n for n in result.notes)
    assert result.self_preference_delta == pytest.approx(1.0 - 0.5)

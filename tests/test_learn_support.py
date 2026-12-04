"""Constructores compartidos por los tests de ``arena.learn`` (sin tests propios)."""

from __future__ import annotations

from collections.abc import Sequence

from arena.evals.models import (
    DEFAULT_WEIGHTS,
    PASS_THRESHOLD,
    CheckResult,
    EvalManifest,
    EvalReport,
    EvalTask,
    Split,
    TaskScore,
)
from arena.learn.models import FeedbackMark, Rule
from arena.trace.schema import RunTrace, StepTrace, ToolCallTrace

STAMP = "2026-12-01T00:00:00+00:00"


def make_score(
    task_id: str,
    final: float,
    *,
    split: Split = "test",
    model: str = "m1",
    cost: float | None = 0.001,
    checks: Sequence[CheckResult] = (),
    run_id: str | None = None,
    run_status: str = "ok",
) -> TaskScore:
    return TaskScore(
        task_id=task_id,
        suite="agente",
        split=split,
        model_id=model,
        source="synthetic",
        run_id=run_id or f"run-{task_id}-{model}",
        run_status=run_status,
        checks=list(checks),
        final_score=final,
        passed=final >= PASS_THRESHOLD,
        cost_usd=cost,
        latency_ms=10.0,
        ttft_ms=1.0,
        tokens_out=5,
        output_chars=20,
    )


def make_report(eval_id: str, scores: Sequence[TaskScore], *, playbook: Sequence[str] = ()) -> EvalReport:
    models = sorted({s.model_id for s in scores})
    return EvalReport(
        manifest=EvalManifest(
            eval_id=eval_id,
            created_at=STAMP,
            arena_version="0.0.0",
            mode="fake",
            suites={"agente": "sha256:x"},
            task_ids=sorted({s.task_id for s in scores}),
            models=models,
            sources=dict.fromkeys(models, "synthetic"),
            judges={},
            weights=dict(DEFAULT_WEIGHTS),
            pass_threshold=PASS_THRESHOLD,
            seed=0,
            pricing_checked="2026-12-01",
            playbook=list(playbook),
        ),
        scores=list(scores),
    )


def make_task(task_id: str = "t1", *, split: Split = "dev", expected: object = "R-0001") -> EvalTask:
    return EvalTask(id=task_id, split=split, system="Eres un agente de reservas.", prompt="Reserva.", expected=expected)


def make_run(run_id: str = "run-t1", task_id: str = "t1", *, model: str = "m1") -> RunTrace:
    step = StepTrace(
        run_id=run_id,
        step=0,
        provider="fake",
        model_id=model,
        source="synthetic",
        t_start=0.0,
        t_first_token=0.1,
        t_end=0.2,
        tokens_in=10,
        cache_read=0,
        cache_write=0,
        tokens_out=5,
        tokens_reasoning=None,
        cost_usd=0.0,
        price_verified=True,
        finish_reason="tool_calls",
        request_hash="sha256:y",
        tool_calls=[
            ToolCallTrace(
                call_id="c0",
                tool_name="crear_reserva",
                tool_args={"personas": 4},
                tool_result='{"error": "sistema caído"}',
                tool_result_hash="sha256:z",
                is_error=True,
            )
        ],
    )
    return RunTrace(
        run_id=run_id,
        task_id=task_id,
        provider="fake",
        model_id=model,
        source="synthetic",
        started_at=0.0,
        ended_at=1.0,
        status="ok",
        final_text="No pude reservar.",
        steps=[step],
    )


def make_mark(run_id: str = "run-t1", task_id: str = "t1", note: str = "check reserva_creada falló") -> FeedbackMark:
    return FeedbackMark(
        run_id=run_id,
        task_id=task_id,
        model_id="m1",
        verdict="bad",
        note=note,
        source="checks",
        created_at=STAMP,
    )


def make_rule(text: str, *, rule_id: str | None = None, status: str = "proposed") -> Rule:
    from arena.learn.reflector import rule_id as make_id

    return Rule.model_validate(
        {
            "id": rule_id or make_id(text),
            "text": text,
            "evidence": ["run-t1"],
            "status": status,
            "proposed_by": "reflector-sintetico",
            "created_at": STAMP,
        }
    )

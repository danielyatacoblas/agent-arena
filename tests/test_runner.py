"""Runner de evaluación con proveedores guionados/sintéticos, checker y retriever falsos."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import arena
from arena.agent.loop import PLAYBOOK_HEADER
from arena.evals.fake import SyntheticCandidate, SyntheticJudge
from arena.evals.judge import LLMJudge
from arena.evals.models import (
    DEFAULT_WEIGHTS,
    PASS_THRESHOLD,
    CheckResult,
    CheckSpec,
    EvalTask,
    JudgeVerdict,
    RetrievalSpec,
    Suite,
)
from arena.evals.runner import (
    SKIP_CHECKS_FAILED,
    combine,
    load_report,
    run_eval,
    save_report,
)
from arena.providers.base import GenerateRequest, Provider, ProviderResponse, UserMessage
from arena.providers.fake import ScriptedProvider, ScriptedTurn
from arena.providers.pricing import PriceTable
from arena.providers.replay import Cassette, RecordingProvider, ReplayProvider
from arena.trace.schema import RunTrace
from arena.trace.store import TraceStore


class Tick:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def ok_checker(task: EvalTask, run: RunTrace) -> list[CheckResult]:
    """Aprueba si la respuesta contiene ``ok``."""
    return [CheckResult(name=c.label, type=c.type, passed="ok" in run.final_text) for c in task.checks]


def _task(
    task_id: str,
    *,
    checks: bool = True,
    rubric: str | None = "Debe ser correcto.",
    suite: str = "agente",
    retrieval: RetrievalSpec | None = None,
) -> EvalTask:
    return EvalTask(
        id=task_id,
        suite=suite,
        system="Eres un asistente.",
        prompt=f"Responde la pregunta {task_id}.",
        checks=[CheckSpec(type="contiene")] if checks else [],
        rubric=rubric,
        retrieval=retrieval,
    )


def _suite(tasks: list[EvalTask], name: str = "agente") -> Suite:
    return Suite(name=name, version_hash="sha256:abc", tasks=tasks)


def _judge_factory(judge: LLMJudge, judge_model: str = "gemini-3.5-flash-lite") -> Any:
    def factory(_model: str) -> tuple[LLMJudge, str]:
        return judge, judge_model

    return factory


def test_combine_weights() -> None:
    v5 = JudgeVerdict(judge_model="j", judge_source="synthetic", raw_score=5, score=1.0, reason="")
    v1 = JudgeVerdict(judge_model="j", judge_source="synthetic", raw_score=1, score=0.0, reason="")
    assert combine(1.0, v5, True, DEFAULT_WEIGHTS) == pytest.approx(1.0)
    assert combine(1.0, v1, True, DEFAULT_WEIGHTS) == pytest.approx(0.7)
    assert combine(None, v5, True, DEFAULT_WEIGHTS) == 1.0  # solo rúbrica
    assert combine(0.5, None, True, DEFAULT_WEIGHTS) == 0.5  # juez sin veredicto
    assert combine(0.5, v5, False, DEFAULT_WEIGHTS) == 0.5  # sin rúbrica
    assert combine(None, None, True, DEFAULT_WEIGHTS) == 0.0


async def test_judge_skipped_when_checks_fail(prices: PriceTable) -> None:
    candidate = ScriptedProvider([ScriptedTurn(text="mal")], name="claude")
    judge_provider = ScriptedProvider([], name="gemini")
    judge = LLMJudge(judge_provider, "gemini-3.5-flash-lite", prices)
    report = await run_eval(
        [_suite([_task("t1")])],
        [(candidate, "claude-haiku-5-5")],
        prices,
        judge_for_model=_judge_factory(judge),
        mode="fake",
        checker=ok_checker,
    )
    (score,) = report.scores
    assert score.judge is None
    assert score.judge_skipped_reason == SKIP_CHECKS_FAILED
    assert judge_provider.requests == []
    assert score.check_score == 0.0
    assert not score.passed


async def test_checks_then_judge_combined(prices: PriceTable) -> None:
    candidate = ScriptedProvider([ScriptedTurn(text="todo ok")], name="claude")
    judge_provider = ScriptedProvider([ScriptedTurn(text='{"razon": "bien", "puntaje": 5}')], name="gemini")
    judge = LLMJudge(judge_provider, "gemini-3.5-flash-lite", prices)
    report = await run_eval(
        [_suite([_task("t1")])],
        [(candidate, "claude-haiku-5-5")],
        prices,
        judge_for_model=_judge_factory(judge),
        mode="fake",
        checker=ok_checker,
    )
    (score,) = report.scores
    assert score.judge is not None
    assert score.judge.raw_score == 5
    assert score.final_score == pytest.approx(1.0)
    assert score.passed
    assert score.output_chars == len("todo ok")
    assert score.cost_usd is not None


async def test_unparsable_judge_falls_back_to_checks(prices: PriceTable) -> None:
    candidate = ScriptedProvider([ScriptedTurn(text="ok")], name="claude")
    judge_provider = ScriptedProvider([ScriptedTurn(text="??"), ScriptedTurn(text="??")], name="gemini")
    judge = LLMJudge(judge_provider, "gemini-3.5-flash-lite", prices)
    report = await run_eval(
        [_suite([_task("t1")])],
        [(candidate, "claude-haiku-5-5")],
        prices,
        judge_for_model=_judge_factory(judge),
        mode="fake",
        checker=ok_checker,
    )
    (score,) = report.scores
    assert score.judge is None
    assert score.judge_skipped_reason is not None
    assert score.judge_skipped_reason.startswith("juez sin veredicto")
    assert score.final_score == 1.0


async def test_playbook_reaches_system_prompt(prices: PriceTable) -> None:
    candidate = ScriptedProvider([ScriptedTurn(text="ok")], name="claude")
    report = await run_eval(
        [_suite([_task("t1", rubric=None)])],
        [(candidate, "claude-haiku-5-5")],
        prices,
        judge_for_model=None,
        mode="fake",
        checker=ok_checker,
        playbook=["Confirma siempre la fecha."],
    )
    system = candidate.requests[0].system
    assert PLAYBOOK_HEADER in system
    assert "- Confirma siempre la fecha." in system
    assert report.manifest.playbook == ["Confirma siempre la fecha."]
    assert report.scores[0].final_score == 1.0


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, k: int, /) -> list[Any]:
        self.calls.append((query, k))
        return [f"chunk-{i}" for i in range(k)]


def fake_augment(prompt: str, chunks: list[Any]) -> str:
    return "CONTEXTO: " + " | ".join(str(c) for c in chunks) + "\n\n" + prompt


async def test_retrieval_augments_prompt(prices: PriceTable) -> None:
    candidate = ScriptedProvider([ScriptedTurn(text="ok")], name="claude")
    retriever = FakeRetriever()
    task = _task("rag-1", rubric=None, retrieval=RetrievalSpec(query="consulta", k=2))
    await run_eval(
        [_suite([task], "rag")],
        [(candidate, "claude-haiku-5-5")],
        prices,
        judge_for_model=None,
        mode="fake",
        checker=ok_checker,
        retriever=retriever,
        augment=fake_augment,
    )
    assert retriever.calls == [("consulta", 2)]
    msg = candidate.requests[0].messages[0]
    assert isinstance(msg, UserMessage)
    assert msg.text.startswith("CONTEXTO: chunk-0 | chunk-1")
    assert task.prompt in msg.text


class Boom:
    name = "claude"

    def source_for(self, model: str) -> str:
        return "synthetic"

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        raise RuntimeError("explotó")


async def test_crash_in_one_candidate_is_isolated(prices: PriceTable) -> None:
    good = ScriptedProvider([ScriptedTurn(text="ok")], name="gemini")
    report = await run_eval(
        [_suite([_task("t1", rubric=None)])],
        [(Boom(), "claude-haiku-5-5"), (good, "gemini-3.5-flash-lite")],
        prices,
        judge_for_model=None,
        mode="fake",
        checker=ok_checker,
    )
    by_model = {s.model_id: s for s in report.scores}
    assert by_model["claude-haiku-5-5"].run_status == "error"
    assert not by_model["claude-haiku-5-5"].passed
    assert by_model["gemini-3.5-flash-lite"].passed


async def test_manifest_and_storage(tmp_path: Path, prices: PriceTable) -> None:
    tasks = [_task("b"), _task("a", checks=False), _task("c", rubric=None)]
    cand = SyntheticCandidate(quality=1.0)
    judge = LLMJudge(SyntheticJudge(), "gemini-3.5-flash-lite", prices)
    report = await run_eval(
        [_suite(tasks)],
        [(cand, "claude-haiku-5-5"), (cand, "claude-sonnet-5-5")],
        prices,
        judge_for_model=_judge_factory(judge),
        mode="fake",
        seed=5,
        store_dir=tmp_path,
        checker=ok_checker,
        tasks=tasks[:2],
        eval_id="ev1",
        cassette="x.json",
    )
    m = report.manifest
    assert m.eval_id == "ev1"
    assert m.arena_version == arena.__version__
    assert m.mode == "fake"
    assert m.suites == {"agente": "sha256:abc"}
    assert m.task_ids == ["a", "b"]
    assert m.models == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert m.sources == {
        "claude-haiku-5-5": "synthetic",
        "claude-sonnet-5-5": "synthetic",
        "gemini-3.5-flash-lite": "synthetic",
    }
    assert m.judges == {"claude-haiku-5-5": "gemini-3.5-flash-lite", "claude-sonnet-5-5": "gemini-3.5-flash-lite"}
    assert m.weights == DEFAULT_WEIGHTS
    assert m.pass_threshold == PASS_THRESHOLD
    assert m.seed == 5
    assert m.pricing_checked == prices.checked
    assert m.cassette == "x.json"
    assert dt.datetime.fromisoformat(m.created_at).tzinfo is not None
    assert [(s.task_id, s.model_id) for s in report.scores] == [
        ("a", "claude-haiku-5-5"),
        ("a", "claude-sonnet-5-5"),
        ("b", "claude-haiku-5-5"),
        ("b", "claude-sonnet-5-5"),
    ]
    runs = TraceStore(tmp_path).load_jsonl()
    assert sorted(r.run_id for r in runs) == sorted(s.run_id for s in report.scores)

    save_report(report, tmp_path)
    assert load_report(tmp_path) == report


def _record_or_replay(
    cand: Provider, judge_provider: Provider, prices: PriceTable, clock: Tick, tasks: Sequence[EvalTask]
) -> Any:
    judge = LLMJudge(judge_provider, "gemini-3.5-flash-lite", prices)

    def factory(model: str) -> tuple[LLMJudge, str]:
        return judge, "gemini-3.5-flash-lite"

    return run_eval(
        [_suite(list(tasks))],
        [(cand, "claude-haiku-5-5"), (cand, "ollama/qwen3:4b")],
        prices,
        judge_for_model=factory,
        mode="fake",
        checker=ok_checker,
        concurrency=1,
        pairwise=True,
        eval_id="fijo",
        clock=clock,
    )


async def test_record_then_replay_gives_identical_report(prices: PriceTable) -> None:
    tasks = [_task(f"t{i}", checks=i % 2 == 0) for i in range(4)]
    cassette = Cassette()
    rec_clock = Tick()
    recorded = await _record_or_replay(
        RecordingProvider(SyntheticCandidate(quality=0.6, clock=rec_clock), cassette),
        RecordingProvider(SyntheticJudge(clock=rec_clock), cassette),
        prices,
        rec_clock,
        tasks,
    )
    assert cassette.entries
    rep_clock = Tick()
    replayed = await _record_or_replay(
        ReplayProvider(cassette, "synthetic", clock=rep_clock),
        ReplayProvider(cassette, "synthetic-judge", clock=rep_clock),
        prices,
        rep_clock,
        tasks,
    )
    exclude = {"manifest": {"created_at"}}
    assert replayed.model_dump(exclude=exclude) == recorded.model_dump(exclude=exclude)
    assert recorded.pairwise
    assert any(s.judge is not None for s in recorded.scores)

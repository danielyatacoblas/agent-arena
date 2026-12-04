"""Runner de evaluación: tareas x candidatos -> checks -> juez -> ``EvalReport`` reproducible.

Orden de puntaje (fijo, declarado en el manifiesto):
1. Checks deterministas primero.
2. Si hay checks y alguno falla, no se llama al juez (no se gasta).
3. ``final``: sin rúbrica = ``check_score``; rúbrica + checks aprobados =
   ``w_checks * check_score + w_judge * juez``; solo rúbrica = juez; juez sin
   veredicto = ``check_score`` (o 0) con el motivo en ``judge_skipped_reason``.
4. ``passed = final >= PASS_THRESHOLD`` y la corrida terminó en ``ok``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import importlib
import itertools
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import arena
from arena.agent.loop import run_agent
from arena.evals.judge.llm import LLMJudge
from arena.evals.judge.routing import family
from arena.evals.models import (
    DEFAULT_WEIGHTS,
    PASS_THRESHOLD,
    CheckResult,
    EvalManifest,
    EvalReport,
    EvalTask,
    JudgeVerdict,
    PairwiseVerdict,
    Suite,
    TaskScore,
)
from arena.providers.base import Clock, Provider, now
from arena.providers.pricing import PriceTable
from arena.providers.registry import Mode
from arena.trace.schema import RunTrace
from arena.trace.store import TraceStore

REPORT_FILE = "report.json"
SKIP_CHECKS_FAILED = "checks fallaron: no se gasta juez"
SKIP_NO_JUDGE = "sin juez configurado"

Checker = Callable[[EvalTask, RunTrace], Sequence[CheckResult]]
Augment = Callable[[str, list[Any]], str]
JudgeFactory = Callable[[str], tuple[LLMJudge, str]]


class RetrieverLike(Protocol):
    def search(self, query: str, k: int, /) -> list[Any]: ...


def _lazy(module: str, attr: str) -> Any:
    """Importa al usarse: suites, scorers y rag los escribe otra área y no son obligatorios aquí."""
    return getattr(importlib.import_module(module), attr)


def new_eval_id() -> str:
    return uuid.uuid4().hex[:12]


def run_id_for(eval_id: str, task_id: str, model: str) -> str:
    """Id de corrida estable: la misma evaluación reproducida da los mismos ids."""
    return hashlib.sha256(f"{eval_id}|{task_id}|{model}".encode()).hexdigest()[:12]


def check_fraction(results: Sequence[CheckResult]) -> float | None:
    if not results:
        return None
    return sum(1 for r in results if r.passed) / len(results)


def combine(
    check_score: float | None, judge: JudgeVerdict | None, has_rubric: bool, weights: Mapping[str, float]
) -> float:
    """Puntaje final según el orden documentado en el módulo."""
    if not has_rubric:
        return check_score if check_score is not None else 0.0
    if judge is None:
        return check_score if check_score is not None else 0.0
    if check_score is None:
        return judge.score
    w_checks = weights.get("checks", DEFAULT_WEIGHTS["checks"])
    w_judge = weights.get("judge", DEFAULT_WEIGHTS["judge"])
    total = w_checks + w_judge
    return (w_checks * check_score + w_judge * judge.score) / total if total else 0.0


def _crashed(provider: Provider, model: str, task: EvalTask, run_id: str, exc: Exception, clock: Clock) -> RunTrace:
    t = clock()
    return RunTrace(
        run_id=run_id,
        task_id=task.id,
        provider=provider.name,
        model_id=model,
        source=provider.source_for(model),
        started_at=t,
        ended_at=t,
        status="error",
        error=f"{type(exc).__name__}: {exc}",
    )


async def _score_one(
    task: EvalTask,
    provider: Provider,
    model: str,
    prices: PriceTable,
    *,
    eval_id: str,
    judge: LLMJudge | None,
    weights: Mapping[str, float],
    playbook: Sequence[str],
    checker: Checker | None,
    retriever: RetrieverLike | None,
    augment: Augment | None,
    clock: Clock,
) -> tuple[TaskScore, RunTrace]:
    run_id = run_id_for(eval_id, task.id, model)
    try:
        prompt: str | None = None
        if task.retrieval is not None:
            retr: RetrieverLike = retriever if retriever is not None else _lazy("arena.rag", "default_retriever")()
            aug: Augment = augment if augment is not None else _lazy("arena.rag", "augment_prompt")
            chunks = retr.search(task.retrieval.query or task.prompt, task.retrieval.k)
            prompt = aug(task.prompt, list(chunks))
        run = await run_agent(
            provider, model, task, prices, run_id=run_id, clock=clock, playbook=playbook, prompt=prompt
        )
    except Exception as exc:  # un fallo en una tarea no tumba la evaluación
        run = _crashed(provider, model, task, run_id, exc, clock)

    checks: list[CheckResult] = []
    if task.checks:
        check_fn: Checker = checker if checker is not None else _lazy("arena.evals.scorers", "run_checks")
        checks = list(check_fn(task, run))
    check_score = check_fraction(checks)

    verdict: JudgeVerdict | None = None
    skipped: str | None = None
    has_rubric = bool(task.rubric)
    if has_rubric:
        if checks and not all(c.passed for c in checks):
            skipped = SKIP_CHECKS_FAILED
        elif run.status != "ok":
            skipped = f"corrida terminó en {run.status}: no se gasta juez"
        elif judge is None:
            skipped = SKIP_NO_JUDGE
        else:
            verdict, error = await judge.score_detail(task, run.final_text)
            if verdict is None:
                skipped = f"juez sin veredicto: {error}"

    final = round(combine(check_score, verdict, has_rubric, weights), 6)
    score = TaskScore(
        task_id=task.id,
        suite=task.suite,
        split=task.split,
        model_id=model,
        source=run.source,
        run_id=run.run_id,
        run_status=run.status,
        checks=checks,
        check_score=check_score,
        judge=verdict,
        judge_skipped_reason=skipped,
        final_score=final,
        passed=final >= PASS_THRESHOLD and run.status == "ok",
        cost_usd=run.cost_usd,
        latency_ms=run.latency_ms,
        ttft_ms=run.first_ttft_ms,
        tokens_out=run.tokens["out"],
        output_chars=len(run.final_text),
    )
    return score, run


def _pair_judge(
    judge_for_model: JudgeFactory, model_a: str, model_b: str, families: Mapping[str, str] | None
) -> LLMJudge | None:
    pair_families = {family(model_a, families), family(model_b, families)}
    for model in (model_a, model_b):
        judge, judge_model = judge_for_model(model)
        if family(judge_model, families) not in pair_families:
            return judge
    return None


async def run_eval(
    suites: Sequence[Suite],
    candidates: Sequence[tuple[Provider, str]],
    prices: PriceTable,
    *,
    judge_for_model: JudgeFactory | None,
    mode: Mode,
    seed: int = 0,
    weights: Mapping[str, float] = DEFAULT_WEIGHTS,
    store_dir: str | Path | None = None,
    playbook: Sequence[str] = (),
    checker: Checker | None = None,
    retriever: RetrieverLike | None = None,
    augment: Augment | None = None,
    tasks: Sequence[EvalTask] | None = None,
    concurrency: int = 4,
    pairwise: bool = False,
    cassette: str | None = None,
    eval_id: str | None = None,
    clock: Clock = now,
    families: Mapping[str, str] | None = None,
) -> EvalReport:
    """Corre cada tarea en cada candidato y arma el reporte con su manifiesto.

    ``tasks`` limita la corrida (por defecto, todas las tareas de ``suites``).
    ``judge_for_model(modelo) -> (juez, id del juez)``; ``None`` = sin juez.
    ``checker``/``retriever``/``augment`` son inyectables; si faltan se importan de
    ``arena.evals.scorers`` y ``arena.rag`` solo cuando una tarea los necesita.
    ``families`` (modelo -> familia base) solo se usa para elegir el juez de cada par.
    """
    eval_id = eval_id or new_eval_id()
    selected = sorted(tasks if tasks is not None else [t for s in suites for t in s.tasks], key=lambda t: t.id)
    models = [m for _, m in candidates]
    judges: dict[str, tuple[LLMJudge, str]] = {}
    if judge_for_model is not None:
        for model in models:
            judges[model] = judge_for_model(model)  # falla antes de gastar si no hay juez válido

    sem = asyncio.Semaphore(max(1, concurrency))

    async def job(task: EvalTask, provider: Provider, model: str) -> tuple[TaskScore, RunTrace]:
        async with sem:
            judge = judges[model][0] if model in judges else None
            return await _score_one(
                task,
                provider,
                model,
                prices,
                eval_id=eval_id,
                judge=judge,
                weights=weights,
                playbook=playbook,
                checker=checker,
                retriever=retriever,
                augment=augment,
                clock=clock,
            )

    results = await asyncio.gather(*(job(t, p, m) for t in selected for p, m in candidates))
    results.sort(key=lambda r: (r[0].task_id, r[0].model_id))
    scores = [s for s, _ in results]
    runs = {(r.task_id, r.model_id): r for _, r in results}

    if store_dir is not None:
        store = TraceStore(store_dir)
        for _, run in results:
            store.save(run)

    pairs: list[PairwiseVerdict] = []
    if pairwise and judge_for_model is not None:
        pairs = await _run_pairwise(selected, sorted(set(models)), runs, judge_for_model, seed, sem, families)

    sources = {m: p.source_for(m) for p, m in candidates}
    for judge, judge_model in judges.values():
        sources.setdefault(judge_model, judge.source)
    manifest = EvalManifest(
        eval_id=eval_id,
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        arena_version=arena.__version__,
        mode=mode,
        suites={s.name: s.version_hash for s in suites},
        task_ids=[t.id for t in selected],
        models=models,
        sources=sources,
        judges={m: jm for m, (_, jm) in judges.items()},
        weights=dict(weights),
        pass_threshold=PASS_THRESHOLD,
        seed=seed,
        pricing_checked=prices.checked,
        playbook=list(playbook),
        cassette=cassette,
    )
    return EvalReport(manifest=manifest, scores=scores, pairwise=pairs)


async def _run_pairwise(
    tasks: Sequence[EvalTask],
    models: Sequence[str],
    runs: Mapping[tuple[str, str], RunTrace],
    judge_for_model: JudgeFactory,
    seed: int,
    sem: asyncio.Semaphore,
    families: Mapping[str, str] | None,
) -> list[PairwiseVerdict]:
    """Pares solo en tareas con rúbrica y corridas ``ok``, con un juez ajeno a ambas familias."""

    async def one(task: EvalTask, model_a: str, model_b: str, judge: LLMJudge) -> PairwiseVerdict:
        async with sem:
            return await judge.compare(
                task,
                runs[(task.id, model_a)].final_text,
                runs[(task.id, model_b)].final_text,
                model_a=model_a,
                model_b=model_b,
                seed=seed,
            )

    jobs: list[Any] = []
    for task in tasks:
        if not task.rubric:
            continue
        for model_a, model_b in itertools.combinations(models, 2):
            run_a, run_b = runs.get((task.id, model_a)), runs.get((task.id, model_b))
            if run_a is None or run_b is None or run_a.status != "ok" or run_b.status != "ok":
                continue
            judge = _pair_judge(judge_for_model, model_a, model_b, families)
            if judge is not None:
                jobs.append(one(task, model_a, model_b, judge))
    verdicts: list[PairwiseVerdict] = list(await asyncio.gather(*jobs))
    verdicts.sort(key=lambda v: (v.task_id, v.model_a, v.model_b))
    return verdicts


def save_report(report: EvalReport, directory: str | Path) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    target = path / REPORT_FILE
    target.write_text(report.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return target


def load_report(directory: str | Path) -> EvalReport:
    path = Path(directory)
    if path.is_dir():
        path = path / REPORT_FILE
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))

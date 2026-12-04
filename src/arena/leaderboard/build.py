"""Construye el leaderboard a partir de un ``EvalReport`` y sus trazas.

Reglas de honestidad (CONTRATO-DEMO):
- Un modelo pago (Claude, Gemini, DeepSeek MaaS) solo aparece "measured" con trazas ``live:*``.
  Si sus datos son sintéticos o de otro origen, la fila queda pendiente y con métricas nulas.
- Los modelos de ``pending_models`` sin corrida ``live:*`` salen como "pendiente de corrida real".
- El costo equivalente a precio del modelo de referencia es una estimación rotulada, nunca un gasto.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from arena.evals.models import EvalManifest, EvalReport, TaskScore
from arena.evals.stats import bootstrap_ci
from arena.providers.base import Usage
from arena.providers.pricing import PriceTable
from arena.providers.registry import PAID_PROVIDERS
from arena.trace.schema import RunTrace, StepTrace
from arena.trace.store import TraceStore

SCHEMA_VERSION = 1
REFERENCE_MODEL = "claude-haiku-5-5"
DEFAULT_PENDING: tuple[str, ...] = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "gemini-3.5-flash-lite",
    "deepseek-v4.1-flash-maas",
)
PENDING_NOTE = "pendiente de corrida real (requiere gasto)"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CONFIDENCE = 0.95

RowStatus = Literal["measured", "pending_real_run"]


def reference_label(reference_model: str = REFERENCE_MODEL) -> str:
    return f"estimación: si fuera {reference_model}"


class PriceSource(BaseModel):
    url: str
    checked: str
    verified: bool


class LeaderboardRow(BaseModel):
    candidate_id: str = Field(description="model_id, o 'model_id + variante' si hay config_label")
    model_id: str
    config_label: str | None = Field(default=None, description="Variante del candidato, p. ej. 'reglas ACE (3)'")
    eval_id: str | None = Field(default=None, description="Evaluación de origen de la fila (None si pendiente)")
    provider: str
    source: str | None
    status: RowStatus
    n_tasks: int | None = None
    mean_score: float | None = None
    score_ci: list[float] | None = None
    pass_rate: float | None = None
    by_suite: dict[str, float] | None = None
    cost_usd_total: float | None = None
    cost_per_success: float | None = None
    cost_usd_equivalent_reference: float | None = Field(
        default=None, description="Estimación: tokens de las corridas a precio de lista del modelo de referencia"
    )
    latency_ms_p50: float | None = None
    latency_ms_p90: float | None = None
    ttft_ms_p50: float | None = None
    judge_model: str | None = None
    family: str | None = Field(default=None, description="Familia base del modelo (p. ej. deepseek-r1:8b -> qwen)")
    judge_family: str | None = Field(default=None, description="Familia del juez; siempre distinta de la del candidato")
    note: str = ""


class Leaderboard(BaseModel):
    schema_version: int = SCHEMA_VERSION
    generated_at: str
    eval_id: str
    manifest: EvalManifest
    reference_model: str = REFERENCE_MODEL
    reference_label: str = reference_label()
    rows: list[LeaderboardRow]
    price_sources: dict[str, PriceSource] = Field(default_factory=dict[str, PriceSource])
    notes: list[str] = Field(default_factory=list[str])


def comparable_dict(lb: Leaderboard) -> dict[str, Any]:
    """Diccionario JSON del leaderboard sin ``generated_at`` (para comparar corridas)."""
    return lb.model_dump(mode="json", exclude={"generated_at"})


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def quantile(values: Sequence[float], q: float) -> float:
    """Percentil con interpolación lineal (igual que numpy ``linear``)."""
    if not values:
        raise ValueError("percentil de una lista vacía")
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def price_date(manifest: EvalManifest) -> dt.date | None:
    """Fecha para precios por período: la de la tabla usada en la corrida (reproducible)."""
    for raw in (manifest.pricing_checked, manifest.created_at[:10]):
        try:
            return dt.date.fromisoformat(raw)
        except ValueError:
            continue
    return None


def step_reference_cost(
    step: StepTrace, prices: PriceTable, reference_model: str = REFERENCE_MODEL, on: dt.date | None = None
) -> float | None:
    """Costo del paso si sus tokens se cobraran al precio de lista de ``reference_model``."""
    usage = Usage(
        tokens_in=step.tokens_in,
        cache_read=step.cache_read,
        cache_write=step.cache_write,
        tokens_out=step.tokens_out,
        tokens_reasoning=step.tokens_reasoning,
    )
    cost = prices.cost(reference_model, usage, on)
    return None if cost is None else cost.usd


def run_reference_cost(
    run: RunTrace, prices: PriceTable, reference_model: str = REFERENCE_MODEL, on: dt.date | None = None
) -> float | None:
    total = 0.0
    for step in run.steps:
        cost = step_reference_cost(step, prices, reference_model, on)
        if cost is None:
            return None
        total += cost
    return round(total, 10)


def is_live(source: str | None) -> bool:
    return bool(source) and str(source).startswith("live:")


def _provider(model: str, prices: PriceTable, runs: Sequence[RunTrace]) -> str:
    try:
        return prices.provider_for(model)
    except KeyError:
        pass
    for run in runs:
        if run.model_id == model:
            return run.provider
    return "desconocido"


def _round(value: float, digits: int = 6) -> float:
    return round(value, digits)


def _source_note(source: str, verified: bool | None, reference_model: str) -> str:
    if source.startswith("ollama:"):
        note = f"salida real local (Ollama); costo real 0; costo equivalente = {reference_label(reference_model)}"
    elif source == "synthetic":
        note = "datos sintéticos (fixture); no es salida real de un modelo"
    elif is_live(source):
        note = "corrida real"
    else:
        note = f"origen {source}"
    if verified is False:
        note += "; precio sin verificar en la fuente oficial"
    return note


def candidate_id(model_id: str, config_label: str | None) -> str:
    return f"{model_id} + {config_label}" if config_label else model_id


def default_config_label(manifest: EvalManifest) -> str | None:
    """Sin etiqueta explícita, una corrida con playbook se rotula como variante con reglas ACE."""
    return f"reglas ACE ({len(manifest.playbook)})" if manifest.playbook else None


def _measured_row(
    model: str,
    config_label: str | None,
    scores: list[TaskScore],
    report: EvalReport,
    runs: Mapping[str, RunTrace],
    prices: PriceTable,
    reference_model: str,
    on: dt.date | None,
) -> LeaderboardRow:
    manifest = report.manifest
    source = manifest.sources.get(model) or scores[0].source
    model_runs = [runs[s.run_id] for s in scores if s.run_id in runs]
    finals = [s.final_score for s in scores]
    passed = sum(1 for s in scores if s.passed)
    ci = bootstrap_ci(finals, resamples=BOOTSTRAP_RESAMPLES, confidence=BOOTSTRAP_CONFIDENCE, seed=manifest.seed)

    suites: dict[str, list[float]] = {}
    for s in scores:
        suites.setdefault(s.suite, []).append(s.final_score)
    by_suite = {name: _round(sum(v) / len(v)) for name, v in sorted(suites.items())}

    costs = [s.cost_usd for s in scores]
    cost_total = None if any(c is None for c in costs) else round(sum(c for c in costs if c is not None), 10)
    cost_per_success = None if cost_total is None or passed == 0 else round(cost_total / passed, 10)

    ref_total: float | None = None
    if len(model_runs) == len(scores):
        parts = [run_reference_cost(r, prices, reference_model, on) for r in model_runs]
        if all(p is not None for p in parts):
            ref_total = round(sum(p for p in parts if p is not None), 10)

    latencies = [s.latency_ms for s in scores]
    ttfts = [s.ttft_ms for s in scores if s.ttft_ms is not None]
    price = prices.get(model)
    note = _source_note(source, None if price is None else price.verified, reference_model)
    if ref_total is None:
        note += "; costo equivalente no disponible (faltan trazas)"
    return LeaderboardRow(
        candidate_id=candidate_id(model, config_label),
        model_id=model,
        config_label=config_label,
        eval_id=manifest.eval_id,
        provider=_provider(model, prices, model_runs),
        source=source,
        status="measured",
        n_tasks=len(scores),
        mean_score=_round(ci.estimate),
        score_ci=[_round(ci.low), _round(ci.high)],
        pass_rate=_round(passed / len(scores)),
        by_suite=by_suite,
        cost_usd_total=cost_total,
        cost_per_success=cost_per_success,
        cost_usd_equivalent_reference=ref_total,
        latency_ms_p50=_round(quantile(latencies, 0.5), 3),
        latency_ms_p90=_round(quantile(latencies, 0.9), 3),
        ttft_ms_p50=_round(quantile(ttfts, 0.5), 3) if ttfts else None,
        judge_model=manifest.judges.get(model),
        family=_family(model),
        judge_family=_family(manifest.judges[model]) if model in manifest.judges else None,
        note=note,
    )


def _pending_row(model: str, prices: PriceTable, note: str = PENDING_NOTE) -> LeaderboardRow:
    return LeaderboardRow(
        candidate_id=model,
        model_id=model,
        provider=_provider(model, prices, []),
        source=None,
        status="pending_real_run",
        family=_family(model),
        note=note,
    )


def _family(model: str) -> str:
    from arena.evals.judge import family

    return family(model)


def _notes(report: EvalReport, rows: list[LeaderboardRow], prices: PriceTable, reference_model: str) -> list[str]:
    m = report.manifest
    weights = " + ".join(f"{w:g}·{name}" for name, w in sorted(m.weights.items()))
    notes = [
        f"Puntaje final = {weights}; la tarea aprueba con puntaje >= {m.pass_threshold:g}.",
        f"IC {BOOTSTRAP_CONFIDENCE:.0%} por bootstrap de percentiles "
        f"({BOOTSTRAP_RESAMPLES} remuestreos, semilla {m.seed}).",
    ]
    ref = prices.get(reference_model)
    if ref is not None:
        notes.append(
            f"Costo equivalente = tokens de cada corrida a precio de lista de {reference_model} "
            f"({ref.source}, consultado {ref.checked}). Es una estimación, no un gasto real."
        )
    notes.append("Ollama corre local: el costo real es 0.")
    judges = sorted(set(m.judges.values()))
    if judges:
        pairs = ", ".join(f"{c} -> {j}" for c, j in sorted(m.judges.items()))
        notes.append(
            f"Juez LLM ({pairs}). Su acuerdo con etiquetas humanas se audita en judge_agreement.json; "
            "sin etiquetas, el juez no está validado."
        )
    if any(r.status == "pending_real_run" for r in rows):
        notes.append(f"Filas '{PENDING_NOTE}': sin trazas live:*; métricas nulas, nada se inventa.")
    for row in rows:
        price = prices.get(row.model_id)
        if row.status == "measured" and price is not None and not price.verified:
            notes.append(f"Precio de {row.model_id} sin verificar en la fuente oficial ({price.source}).")
    return notes


def _rank_key(row: LeaderboardRow) -> tuple[float, str]:
    return (-(row.mean_score or 0.0), row.candidate_id)


def build_leaderboard(
    report: EvalReport,
    runs: Mapping[str, RunTrace],
    prices: PriceTable,
    *,
    pending_models: Sequence[str] = DEFAULT_PENDING,
    reference_model: str = REFERENCE_MODEL,
    generated_at: str | None = None,
    config_label: str | None = None,
) -> Leaderboard:
    """Agrega ``report`` por modelo. ``runs`` mapea ``run_id`` a su traza.

    ``config_label`` rotula la variante (p. ej. "reglas ACE"); por defecto se deduce del playbook.
    """
    manifest = report.manifest
    label = config_label if config_label is not None else default_config_label(manifest)
    on = price_date(manifest)
    by_model: dict[str, list[TaskScore]] = {}
    for score in report.scores:
        by_model.setdefault(score.model_id, []).append(score)

    measured: list[LeaderboardRow] = []
    forced_pending: list[LeaderboardRow] = []
    for model in sorted(by_model):
        scores = by_model[model]
        sources = {manifest.sources.get(model) or s.source for s in scores}
        provider = _provider(model, prices, [runs[s.run_id] for s in scores if s.run_id in runs])
        if provider in PAID_PROVIDERS and not all(is_live(src) for src in sources):
            shown = ", ".join(sorted(sources))
            note = f"{PENDING_NOTE}; hay datos '{shown}' que no se publican como resultado de {model}"
            forced_pending.append(_pending_row(model, prices, note))
            continue
        measured.append(_measured_row(model, label, scores, report, runs, prices, reference_model, on))

    measured.sort(key=_rank_key)
    # Un modelo con puntajes ya es fila medida (live) o pendiente forzada: no se duplica.
    pending = [_pending_row(m, prices) for m in dict.fromkeys(pending_models) if m not in by_model]
    rows = [*measured, *pending, *sorted(forced_pending, key=lambda r: r.model_id)]

    price_sources: dict[str, PriceSource] = {}
    for model in sorted({r.model_id for r in rows} | {reference_model}):
        price = prices.get(model)
        if price is not None:
            price_sources[model] = PriceSource(url=price.source, checked=price.checked, verified=price.verified)

    return Leaderboard(
        generated_at=generated_at or now_iso(),
        eval_id=manifest.eval_id,
        manifest=manifest,
        reference_model=reference_model,
        reference_label=reference_label(reference_model),
        rows=rows,
        price_sources=price_sources,
        notes=_notes(report, rows, prices, reference_model),
    )


def merge_leaderboards(primary: Leaderboard, *others: Leaderboard, generated_at: str | None = None) -> Leaderboard:
    """Une filas medidas de varias evaluaciones (p. ej. base vs. "+ reglas ACE") en un ranking.

    El manifiesto es el de ``primary``; cada fila guarda su ``eval_id``. Un ``candidate_id``
    repetido es un error: dos variantes iguales necesitan etiquetas distintas.
    """
    boards = (primary, *others)
    measured = [r for lb in boards for r in lb.rows if r.status == "measured"]
    ids = [r.candidate_id for r in measured]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"candidate_id repetido entre evaluaciones: {', '.join(dupes)}; usa config_label distintos")
    live = {r.model_id for r in measured if is_live(r.source)}
    pending: dict[str, LeaderboardRow] = {}
    for lb in boards:
        for row in lb.rows:
            if row.status != "measured" and row.model_id not in live and row.candidate_id not in ids:
                pending.setdefault(row.candidate_id, row)
    price_sources: dict[str, PriceSource] = {}
    for lb in boards:
        price_sources.update(lb.price_sources)
    notes = list(primary.notes)
    for lb in others:
        m = lb.manifest
        notes.append(
            f"Incluye filas de la evaluación {m.eval_id} (modo {m.mode}, semilla {m.seed}, {len(m.task_ids)} tareas)."
        )
        if sorted(m.task_ids) != sorted(primary.manifest.task_ids):
            notes.append(f"La evaluación {m.eval_id} usa otras tareas: sus filas no son comparables directamente.")
    return primary.model_copy(
        update={
            "generated_at": generated_at or primary.generated_at,
            "rows": [*sorted(measured, key=_rank_key), *pending.values()],
            "price_sources": dict(sorted(price_sources.items())),
            "notes": notes,
        }
    )


def load_report(eval_dir: str | Path) -> EvalReport:
    path = Path(eval_dir) / "report.json"
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def load_runs(eval_dir: str | Path) -> dict[str, RunTrace]:
    return {run.run_id: run for run in TraceStore(eval_dir).load_jsonl()}


def load_eval(eval_dir: str | Path) -> tuple[EvalReport, dict[str, RunTrace]]:
    """Lee ``DIR/report.json`` y ``DIR/runs.jsonl`` sin depender del runner."""
    return load_report(eval_dir), load_runs(eval_dir)

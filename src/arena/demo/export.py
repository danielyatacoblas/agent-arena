"""``arena demo export``: escribe ``demo/export/`` con el formato de CONTRATO-DEMO.

Layout (solo dentro de ``out_dir``)::

    manifest.json
    leaderboard.json
    runs/<task_id>.json        misma tarea en varios candidatos + pendientes
    traces/<run_id>.json       traza en el formato común del contrato
    ace.json                   AceReport o {"status": "pending", ...}
    judge_agreement.json       JudgeAgreement (pending_labels si no hay etiquetas humanas)

Honestidad: solo se exportan trazas de filas "measured". Un modelo pago sin trazas ``live:*``
queda en ``pending`` con nota, aunque existan datos sintéticos con su nombre.
Salida determinista (claves ordenadas, orden estable) salvo ``generated_at``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import arena
from arena.agent.tasks import AgentTask
from arena.evals.models import EvalReport, JudgeAgreement, TaskScore
from arena.leaderboard.build import (
    DEFAULT_PENDING,
    REFERENCE_MODEL,
    Leaderboard,
    LeaderboardRow,
    build_leaderboard,
    load_eval,
    merge_leaderboards,
    now_iso,
    price_date,
    reference_label,
    step_reference_cost,
)
from arena.leaderboard.export import dumps
from arena.learn.models import AceReport
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunTrace

PROJECT = "agent-arena"
REPO_URL = "https://github.com/danielyatacoblas/agent-arena"
EXPORT_FILES = ("manifest.json", "leaderboard.json", "ace.json", "judge_agreement.json")
EXPORT_DIRS = ("traces", "runs")
KIND_ORDER = {"leaderboard": 0, "run": 1, "trace": 2, "ace": 3, "judge_agreement": 4}
ACE_PENDING_REASON = "sin corrida ACE todavía: requiere corridas test antes y después de aprobar reglas"
AGREEMENT_PENDING_NOTE = "sin etiquetas humanas todavía: no se calcula ni se inventa kappa"
PROMPT_MISSING_NOTE = "prompt no disponible: no se pudo cargar la suite de la tarea"


class ExportError(ValueError):
    """Exportación rechazada (ruta insegura o datos incoherentes)."""


# --- rutas seguras -----------------------------------------------------------------


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return slug or "item"


def _slugs(ids: Sequence[str]) -> dict[str, str]:
    """Nombre de archivo estable por id. Si dos ids chocan, se agrega un hash corto."""
    base = {i: _slug(i) for i in ids}
    counts: dict[str, int] = {}
    for s in base.values():
        counts[s] = counts.get(s, 0) + 1
    return {i: s if counts[s] == 1 else f"{s}-{hashlib.sha256(i.encode()).hexdigest()[:8]}" for i, s in base.items()}


def _inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise ExportError(f"ruta fuera de la carpeta de exportación: {rel}")
    return target


def _write_json(root: Path, rel: str, data: object) -> None:
    target = _inside(root, rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(data), encoding="utf-8", newline="\n")


def _prepare_out(out_dir: str | Path, eval_dirs: Sequence[Path]) -> Path:
    out = Path(out_dir).resolve()
    if out == Path(out.anchor) or out == Path.home().resolve():
        raise ExportError(f"carpeta de exportación demasiado amplia: {out}")
    if out.exists() and not out.is_dir():
        raise ExportError(f"{out} existe y no es una carpeta")
    for eval_dir in eval_dirs:
        if out == eval_dir.resolve():
            raise ExportError("la carpeta de exportación no puede ser la de la evaluación")
    for name in EXPORT_DIRS:
        if (out / name).is_symlink():
            raise ExportError(f"{out / name} es un enlace simbólico: no se escribe a través de él")
    out.mkdir(parents=True, exist_ok=True)
    _clear_previous(out)
    return out


def _clear_previous(out: Path) -> None:
    """Borra solo archivos de una exportación anterior; nada más dentro de ``out``."""
    for name in EXPORT_FILES:
        path = out / name
        if path.is_file():
            path.unlink()
    for name in EXPORT_DIRS:
        folder = out / name
        if folder.is_dir() and not folder.is_symlink():
            for path in folder.glob("*.json"):
                if path.is_file():
                    path.unlink()


# --- tareas ------------------------------------------------------------------------


def _load_tasks(task_ids: Sequence[str]) -> dict[str, AgentTask]:
    """Carga las tareas con el loader de suites (import diferido). Vacío si no está disponible."""
    try:
        suites_mod: Any = importlib.import_module("arena.evals.suites")
        suites: Any = suites_mod.load_suites()
    except (ImportError, OSError, ValueError):
        return {}
    found: dict[str, AgentTask] = {}
    wanted = set(task_ids)
    for suite in cast(list[Any], suites):
        for task in cast(list[AgentTask], suite.tasks):
            if task.id in wanted:
                found[task.id] = task
    return found


# --- trazas ------------------------------------------------------------------------


def _ms(value: float) -> int:
    return max(0, round(value * 1000))


def trace_to_contract(
    run: RunTrace,
    prices: PriceTable,
    *,
    title: str,
    input_text: str,
    input_note: str | None = None,
    reference_model: str = REFERENCE_MODEL,
    on: dt.date | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convierte un ``RunTrace`` al formato común ``traces/<id>.json``."""
    label = reference_label(reference_model)
    is_ollama = run.provider == "ollama"
    steps: list[dict[str, Any]] = []
    total_ref = 0.0
    ref_known = True
    for step in run.steps:
        price = None if is_ollama else prices.get(step.model_id)
        ref = step_reference_cost(step, prices, reference_model, on)
        if ref is None:
            ref_known = False
        else:
            total_ref += ref
        data: dict[str, Any] = {
            "finish_reason": step.finish_reason,
            "ttft_ms": step.ttft_ms,
            "tokens_reasoning": step.tokens_reasoning,
            "price_verified": step.price_verified,
            "cost_usd_equivalent_reference": ref,
            "cost_reference_label": label,
        }
        if step.error:
            data["error"] = step.error
        started = _ms(step.t_start - run.started_at)
        steps.append(
            {
                "type": "llm",
                "provider": step.provider,
                "model": step.model_id,
                "started_ms": started,
                "duration_ms": _ms(step.t_end - step.t_start),
                "tokens_in": step.tokens_in + step.cache_read + step.cache_write,
                "tokens_out": step.tokens_out,
                "cost_usd_estimated": 0.0 if is_ollama else step.cost_usd,
                "price_source": None if price is None else {"url": price.source, "checked": price.checked},
                "content": step.text,
                "data": data,
            }
        )
        tool_start = _ms(step.t_end - run.started_at)
        for call in step.tool_calls:
            base: dict[str, Any] = {
                "provider": None,
                "model": None,
                "started_ms": tool_start,
                "duration_ms": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd_estimated": 0.0,
                "price_source": None,
            }
            steps.append(
                {
                    **base,
                    "type": "tool_call",
                    "content": json.dumps(call.tool_args, ensure_ascii=False, sort_keys=True),
                    "data": {"tool_name": call.tool_name, "call_id": call.call_id, "parse_error": call.parse_error},
                }
            )
            steps.append(
                {
                    **base,
                    "type": "tool_result",
                    "content": call.tool_result,
                    "data": {
                        "tool_name": call.tool_name,
                        "call_id": call.call_id,
                        "is_error": call.is_error,
                        "tool_result_hash": call.tool_result_hash,
                    },
                }
            )
    tokens = run.tokens
    trace: dict[str, Any] = {
        "id": run.run_id,
        "title": title,
        "source": run.source,
        "input": input_text,
        "steps": steps,
        "output": run.final_text,
        "metrics": {
            "latency_ms": run.latency_ms,
            "ttft_ms": run.first_ttft_ms,
            "tokens_total": tokens["in"] + tokens["cache_read"] + tokens["cache_write"] + tokens["out"],
            "cost_usd_estimated": 0.0 if is_ollama else run.cost_usd,
            "cost_usd_equivalent_reference": round(total_ref, 10) if ref_known else None,
            "cost_reference_label": label,
        },
        "task_id": run.task_id,
        "model_id": run.model_id,
        "provider": run.provider,
        "status": run.status,
    }
    if run.error:
        trace["error"] = run.error
    if input_note:
        trace["input_note"] = input_note
    if extra:
        trace.update(extra)
    return trace


# --- exportación -------------------------------------------------------------------


def _ace_payload(ace_path: str | Path | None) -> tuple[dict[str, Any], str, str]:
    if ace_path is None:
        return {"status": "pending", "reason": ACE_PENDING_REASON}, "pending", "ACE: pendiente"
    ace = AceReport.model_validate_json(Path(ace_path).read_text(encoding="utf-8"))
    return ace.model_dump(mode="json"), ace.model_source, f"ACE antes/después · {ace.model_id}"


def _agreement_payload(agreement_path: str | Path | None, report: EvalReport) -> tuple[dict[str, Any], str]:
    if agreement_path is not None:
        agreement = JudgeAgreement.model_validate_json(Path(agreement_path).read_text(encoding="utf-8"))
    else:
        agreement = JudgeAgreement(
            status="pending_labels",
            eval_id=report.manifest.eval_id,
            judge_models=sorted(set(report.manifest.judges.values())),
            n_labels=0,
            notes=[AGREEMENT_PENDING_NOTE],
        )
    source = "human_labels" if agreement.status == "ok" else "pending"
    return agreement.model_dump(mode="json"), source


def _join_sources(sources: set[str]) -> str:
    return ",".join(sorted(sources)) if sources else "pending"


def export_demo(
    eval_dir: str | Path,
    out_dir: str | Path,
    prices: PriceTable,
    *,
    ace_path: str | Path | None = None,
    agreement_path: str | Path | None = None,
    repo_url: str = REPO_URL,
    version: str = arena.__version__,
    extra_eval_dirs: Sequence[str | Path] = (),
    pending_models: Sequence[str] = DEFAULT_PENDING,
    reference_model: str = REFERENCE_MODEL,
    tasks: Mapping[str, AgentTask] | None = None,
    generated_at: str | None = None,
) -> Path:
    """Escribe la demo en ``out_dir`` y devuelve la ruta de ``manifest.json``.

    ``extra_eval_dirs`` suma variantes (p. ej. la corrida "+ reglas ACE") al mismo leaderboard.
    """
    stamp = generated_at or now_iso()
    eval_dirs = [Path(eval_dir), *(Path(d) for d in extra_eval_dirs)]
    loaded = [load_eval(d) for d in eval_dirs]
    boards = [
        build_leaderboard(
            report, runs, prices, pending_models=pending_models, reference_model=reference_model, generated_at=stamp
        )
        for report, runs in loaded
    ]
    lb: Leaderboard = merge_leaderboards(boards[0], *boards[1:], generated_at=stamp)
    out = _prepare_out(out_dir, eval_dirs)

    reports = {report.manifest.eval_id: report for report, _ in loaded}
    all_runs: dict[str, RunTrace] = {}
    for _, runs in loaded:
        all_runs.update(runs)
    task_ids = sorted({s.task_id for r in reports.values() for s in r.scores})
    task_map = dict(tasks) if tasks is not None else _load_tasks(task_ids)

    measured = [r for r in lb.rows if r.status == "measured"]
    pending_rows = [r for r in lb.rows if r.status != "measured"]
    # (fila, puntaje) por tarea, en el orden del ranking.
    by_task: dict[str, list[tuple[LeaderboardRow, TaskScore]]] = {}
    task_info: dict[str, TaskScore] = {}
    for report in reports.values():
        for score in report.scores:
            task_info.setdefault(score.task_id, score)
    for row in measured:
        report = reports[row.eval_id or lb.eval_id]
        for score in report.scores:
            if score.model_id == row.model_id:
                by_task.setdefault(score.task_id, []).append((row, score))

    exported = sorted({score.run_id for pairs in by_task.values() for _, score in pairs if score.run_id in all_runs})
    names = _slugs(exported)
    items: list[dict[str, Any]] = []

    for run_id in exported:
        run = all_runs[run_id]
        row = next(r for pairs in by_task.values() for r, s in pairs if s.run_id == run_id)
        task = task_map.get(run.task_id)
        manifest = reports[row.eval_id or lb.eval_id].manifest
        title = f"{run.task_id} · {row.candidate_id}"
        trace = trace_to_contract(
            run,
            prices,
            title=title,
            input_text=task.prompt if task else "",
            input_note=None if task else PROMPT_MISSING_NOTE,
            reference_model=reference_model,
            on=price_date(manifest),
            extra={"candidate_id": row.candidate_id, "config_label": row.config_label, "eval_id": row.eval_id},
        )
        rel = f"traces/{names[run_id]}.json"
        _write_json(out, rel, trace)
        items.append({"id": names[run_id], "title": title, "kind": "trace", "path": rel, "source": run.source})

    task_names = _slugs(task_ids)
    for task_id in task_ids:
        info = task_info[task_id]
        task = task_map.get(task_id)
        models: list[dict[str, Any]] = []
        for row, score in by_task.get(task_id, []):
            run = all_runs.get(score.run_id)
            tokens = None if run is None else run.tokens
            models.append(
                {
                    "candidate_id": row.candidate_id,
                    "model_id": row.model_id,
                    "config_label": row.config_label,
                    "eval_id": row.eval_id,
                    "source": score.source,
                    "status": score.run_status,
                    "score": score.final_score,
                    "passed": score.passed,
                    "check_score": score.check_score,
                    "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in score.checks],
                    "judge": None
                    if score.judge is None
                    else {
                        "model": score.judge.judge_model,
                        "source": score.judge.judge_source,
                        "raw_score": score.judge.raw_score,
                        "reason": score.judge.reason,
                    },
                    "judge_skipped_reason": score.judge_skipped_reason,
                    "trace_path": f"traces/{names[score.run_id]}.json" if score.run_id in names else None,
                    "metrics": {
                        "latency_ms": score.latency_ms,
                        "ttft_ms": score.ttft_ms,
                        "tokens_total": None
                        if tokens is None
                        else tokens["in"] + tokens["cache_read"] + tokens["cache_write"] + tokens["out"],
                        "cost_usd_estimated": 0.0 if run is not None and run.provider == "ollama" else score.cost_usd,
                    },
                }
            )
        payload: dict[str, Any] = {
            "task_id": task_id,
            "suite": info.suite,
            "split": info.split,
            "title": f"{task_id} · suite {info.suite}",
            "prompt": task.prompt if task else "",
            "models": models,
            "pending": [
                {"model_id": r.model_id, "candidate_id": r.candidate_id, "status": "pending_real_run", "note": r.note}
                for r in pending_rows
            ],
        }
        if task is None:
            payload["prompt_note"] = PROMPT_MISSING_NOTE
        rel = f"runs/{task_names[task_id]}.json"
        _write_json(out, rel, payload)
        sources = {m["source"] for m in models}
        items.append(
            {
                "id": task_names[task_id],
                "title": payload["title"],
                "kind": "run",
                "path": rel,
                "source": _join_sources(sources),
            }
        )

    _write_json(out, "leaderboard.json", lb.model_dump(mode="json"))
    lb_sources = {r.source for r in measured if r.source}
    items.append(
        {
            "id": "leaderboard",
            "title": f"Leaderboard · {lb.eval_id}",
            "kind": "leaderboard",
            "path": "leaderboard.json",
            "source": _join_sources(lb_sources),
        }
    )

    ace, ace_source, ace_title = _ace_payload(ace_path)
    _write_json(out, "ace.json", ace)
    items.append({"id": "ace", "title": ace_title, "kind": "ace", "path": "ace.json", "source": ace_source})

    agreement, agreement_source = _agreement_payload(agreement_path, reports[lb.eval_id])
    _write_json(out, "judge_agreement.json", agreement)
    items.append(
        {
            "id": "judge_agreement",
            "title": "Acuerdo juez vs. humano (kappa)",
            "kind": "judge_agreement",
            "path": "judge_agreement.json",
            "source": agreement_source,
        }
    )

    items.sort(key=lambda i: (KIND_ORDER[i["kind"]], i["id"]))
    manifest_doc = {
        "project": PROJECT,
        "version": version,
        "generated_at": stamp,
        "repo_url": repo_url,
        "eval_id": lb.eval_id,
        "items": items,
    }
    _write_json(out, "manifest.json", manifest_doc)
    return out / "manifest.json"

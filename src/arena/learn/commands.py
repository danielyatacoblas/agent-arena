"""CLI ``arena ace``: bucle de aprendizaje inspirado en ACE (arxiv 2510.04618), con aprobación humana.

Flujo:
1. ``arena ace marks --eval DIR --out feedback.jsonl``: marca las tareas dev fallidas.
2. ``arena ace reflect --eval DIR --feedback F --reflector M --mode fake|ollama|live --playbook P``:
   el Reflector propone reglas y el Curator las filtra. Quedan ``proposed``.
3. ``arena ace review|approve|reject|retire``: una persona decide. Nada entra al prompt solo.
4. ``arena eval --playbook P`` (otra área) corre la re-evaluación.
5. ``arena ace report --before DIR --after DIR --playbook P --model M --out ace.json``:
   delta en test con IC pareado, tareas arregladas/rotas y costo extra.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

from arena.evals.models import EvalReport, EvalTask, Suite
from arena.learn.abtest import ace_report
from arena.learn.curator import curate
from arena.learn.feedback import FeedbackStore, marks_from_checks
from arena.learn.models import FeedbackMark, Playbook, Rule
from arena.learn.playbook import (
    approve,
    load_playbook,
    reject,
    retire,
    retirement_candidates,
    save_playbook,
    update_counters,
)
from arena.learn.reflector import SYNTHETIC_REFLECTOR_MODEL, Reflector, synthetic_reflector_provider
from arena.providers.base import Provider, ProviderError
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunTrace
from arena.trace.store import TraceStore

DEFAULT_PLAYBOOK = "playbook.yaml"


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def load_eval_report(path: str | Path) -> EvalReport:
    """Lee ``DIR/report.json`` (o el archivo indicado) sin depender del runner."""
    p = Path(path)
    if p.is_dir():
        p = p / "report.json"
    return EvalReport.model_validate_json(p.read_text(encoding="utf-8"))


def load_eval_tasks(root: str | None = None) -> dict[str, EvalTask]:
    """Tareas de todas las suites, por id. Import diferido de ``arena.evals.suites``."""
    module = importlib.import_module("arena.evals.suites")
    load_suites = cast(Callable[..., Sequence[Suite]], module.load_suites)
    return {task.id: task for suite in load_suites(names=None, root=root) for task in suite.tasks}


# --- marks -------------------------------------------------------------------------------


def cmd_marks(args: argparse.Namespace, _prices: PriceTable) -> int:
    report = load_eval_report(args.eval)
    marks = marks_from_checks(report)
    FeedbackStore(args.out).add_many(marks)
    print(f"{len(marks)} marcas (tareas dev fallidas, fuente checks) agregadas a {args.out}")
    return 0


# --- reflect -----------------------------------------------------------------------------

Work = tuple[FeedbackMark, RunTrace, EvalTask]


def _collect_work(marks: Sequence[FeedbackMark], runs: dict[str, RunTrace], tasks: dict[str, EvalTask]) -> list[Work]:
    work: list[Work] = []
    for mark in marks:
        run, task = runs.get(mark.run_id), tasks.get(mark.task_id)
        if run is None or task is None:
            _err(f"omitida {mark.run_id}: falta la corrida o la tarea {mark.task_id}")
            continue
        if task.split != "dev":
            _err(f"omitida {mark.run_id}: {task.id} es {task.split}; el Reflector solo ve dev")
            continue
        work.append((mark, run, task))
    return work


async def _reflect_all(reflector: Reflector, work: Sequence[Work], playbook: Playbook) -> list[Rule]:
    proposed: list[Rule] = []
    for mark, run, task in work:
        try:
            rules = await reflector.propose(mark, run, task, [*playbook.rules, *proposed])
        except ProviderError as exc:
            _err(f"Reflector falló en {mark.run_id}: {exc}")
            continue
        proposed.extend(rules)
    return proposed


def _reflector_provider(args: argparse.Namespace, prices: PriceTable, work: Sequence[Work]) -> tuple[Provider, str]:
    if args.mode == "fake":
        return synthetic_reflector_provider([m for m, _, _ in work]), args.reflector or SYNTHETIC_REFLECTOR_MODEL
    if not args.reflector:
        raise ValueError("--reflector es obligatorio en modo ollama o live")
    from arena.providers.registry import make_candidate

    prices.provider_for(args.reflector)  # KeyError temprano si no está en la tabla
    return make_candidate(args.reflector, args.mode, prices, allow_spend=args.yes), args.reflector


def cmd_reflect(args: argparse.Namespace, prices: PriceTable) -> int:
    marks = [m for m in FeedbackStore(args.feedback).load() if m.verdict == "bad"]
    runs = {r.run_id: r for r in TraceStore(args.eval).load_jsonl()}
    tasks = load_eval_tasks(args.suites_root)
    work = _collect_work(marks, runs, tasks)
    if not work:
        print("no hay marcas dev con corrida y tarea: nada que reflexionar")
        return 0
    try:
        provider, model = _reflector_provider(args, prices, work)
    except PermissionError as exc:
        _err(f"{exc}. Repite con --yes para confirmar el gasto, o usa --mode fake / ollama.")
        return 2
    except (KeyError, ValueError, RuntimeError) as exc:
        _err(str(exc.args[0]) if exc.args else str(exc))
        return 2
    reflector = Reflector(provider, model)
    playbook = load_playbook(args.playbook)
    proposed = asyncio.run(_reflect_all(reflector, work, playbook))
    result = curate(playbook, proposed)
    save_playbook(playbook, args.playbook)
    print(f"Reflector {model} ({reflector.source}): {len(proposed)} reglas propuestas sobre {len(work)} marcas")
    print(
        f"Curator: {len(result.added)} agregadas, {len(result.duplicates)} duplicadas, "
        f"{len(result.contradictions)} contradictorias, {len(result.rejected_full)} sin cupo"
    )
    for rule in result.added:
        print(f"  {rule.id} [proposed] {rule.text}")
    print(f"Pendientes de aprobación humana: arena ace review --playbook {args.playbook}")
    return 0


# --- review / approve / reject / retire --------------------------------------------------


def format_rules(rules: Sequence[Rule]) -> str:
    if not rules:
        return "(playbook vacío)"
    lines: list[str] = []
    for r in rules:
        evidence = ",".join(r.evidence) or "-"
        lines.append(
            f"{r.id}  [{r.status}]  ayudó {r.helped} / dañó {r.harmed}  "
            f"aprobó: {r.approved_by or '-'}  propuso: {r.proposed_by}  evidencia: {evidence}"
        )
        lines.append(f"    {r.text}")
    return "\n".join(lines)


def cmd_review(args: argparse.Namespace, _prices: PriceTable) -> int:
    playbook = load_playbook(args.playbook)
    print(format_rules(playbook.rules))
    pending = sum(1 for r in playbook.rules if r.status == "proposed")
    active = len(playbook.active_texts())
    print(f"\n{active} aprobadas (entran al prompt) · {pending} propuestas (no entran hasta aprobarlas)")
    for rule in retirement_candidates(playbook):
        print(f"propuesta de retiro: {rule.id} dañó {rule.harmed} > ayudó {rule.helped} (arena ace retire {rule.id})")
    return 0


def _change(args: argparse.Namespace, action: Callable[[Playbook, str], Rule], verb: str) -> int:
    playbook = load_playbook(args.playbook)
    try:
        rule = action(playbook, args.rule_id)
    except KeyError as exc:
        _err(str(exc.args[0]))
        return 2
    except ValueError as exc:
        _err(str(exc))
        return 2
    save_playbook(playbook, args.playbook)
    print(f"{rule.id} {verb}: {rule.text}")
    return 0


def cmd_approve(args: argparse.Namespace, _prices: PriceTable) -> int:
    approver: str = args.by
    return _change(args, lambda pb, rid: approve(pb, rid, approver), f"aprobada por {approver.strip()}")


def cmd_reject(args: argparse.Namespace, _prices: PriceTable) -> int:
    return _change(args, reject, "rechazada")


def cmd_retire(args: argparse.Namespace, _prices: PriceTable) -> int:
    return _change(args, retire, "retirada")


# --- report ------------------------------------------------------------------------------


def evaluated_rules(playbook: Playbook, after: EvalReport) -> list[Rule]:
    """Reglas que entraron al prompt en ``after``: por texto del manifiesto; si no lo registra, las aprobadas."""
    texts = after.manifest.playbook
    if texts:
        by_text = {r.text: r for r in playbook.rules}
        missing = [t for t in texts if t not in by_text]
        if missing:
            _err(f"aviso: {len(missing)} reglas del manifiesto no están en el playbook")
        return [by_text[t] for t in texts if t in by_text]
    _err("aviso: el manifiesto 'después' no registra playbook; se asumen las reglas aprobadas")
    return [r for r in playbook.rules if r.status == "approved"]


def _reflector_info(rules: Sequence[Rule], source: str | None) -> tuple[str, str]:
    models = sorted({r.proposed_by for r in rules})
    model = ",".join(models) or "-"
    if source:
        return model, source
    sources = {r.proposed_source for r in rules}
    if len(sources) == 1 and None not in sources:
        return model, str(sources.pop())
    if models == [SYNTHETIC_REFLECTOR_MODEL]:
        return model, "synthetic"
    return model, "desconocido"


def _money(value: float | None) -> str:
    return "-" if value is None else f"{value:.6f}"


def cmd_report(args: argparse.Namespace, _prices: PriceTable) -> int:
    before, after = load_eval_report(args.before), load_eval_report(args.after)
    playbook = load_playbook(args.playbook)
    rules = evaluated_rules(playbook, after)
    reflector_model, reflector_source = _reflector_info(rules, args.reflector_source)
    try:
        report = ace_report(
            before,
            after,
            rules,
            model_id=args.model,
            reflector_model=reflector_model,
            reflector_source=reflector_source,
            seed=args.seed,
        )
    except ValueError as exc:
        _err(str(exc))
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    low, high = report.delta_ci
    verdict = "concluyente" if report.conclusive else "no concluyente (el IC cruza 0)"
    print(f"ACE · {report.model_id} · split test · {report.before.n_tasks} tareas pareadas")
    print(f"reglas: {len(rules)} · {report.rules_status_note}")
    print(f"puntaje medio {report.before.mean_score:.3f} -> {report.after.mean_score:.3f}")
    print(f"delta {report.delta_mean:+.3f}  IC95% [{low:+.3f}, {high:+.3f}]  {verdict}")
    print(f"arregladas: {', '.join(report.fixed_tasks) or '-'} · rotas: {', '.join(report.broken_tasks) or '-'}")
    print(
        f"tokens extra de prompt (estimado): {report.extra_prompt_tokens} · "
        f"costo extra USD: {_money(report.extra_cost_usd)}"
    )
    if args.update_counters:
        update = update_counters(playbook, before, after, rule_ids=[r.id for r in rules])
        save_playbook(playbook, args.playbook)
        print(f"contadores: +{len(update.fixed)} ayudó / +{len(update.broken)} dañó en {len(update.credited)} reglas")
        for rule in retirement_candidates(playbook):
            print(f"propuesta de retiro: {rule.id} (dañó {rule.harmed} > ayudó {rule.helped})")
    print(f"reporte en {out.resolve()}")
    return 0


# --- registro ----------------------------------------------------------------------------


def register(sub: Any) -> None:
    """Registra ``arena ace`` y sus subcomandos en el parser principal."""
    ace: argparse.ArgumentParser = sub.add_parser(
        "ace", help="aprendizaje de reglas (inspirado en ACE) con aprobación humana"
    )
    ace_sub = ace.add_subparsers(dest="ace_command", required=True)

    marks = ace_sub.add_parser("marks", help="marca las tareas dev fallidas de una evaluación")
    marks.add_argument("--eval", required=True, help="carpeta de la evaluación (report.json)")
    marks.add_argument("--out", default="feedback.jsonl", help="archivo JSONL de marcas")
    marks.set_defaults(func=cmd_marks)

    reflect = ace_sub.add_parser("reflect", help="el Reflector propone reglas (quedan pendientes de aprobación)")
    reflect.add_argument("--eval", required=True, help="carpeta de la evaluación (runs.jsonl)")
    reflect.add_argument("--feedback", required=True, help="archivo JSONL de marcas")
    reflect.add_argument("--reflector", help="modelo del Reflector (en fake es opcional)")
    reflect.add_argument("--mode", choices=["fake", "ollama", "live"], default="fake")
    reflect.add_argument("--playbook", default=DEFAULT_PLAYBOOK)
    reflect.add_argument("--suites-root", help="carpeta alternativa de suites")
    reflect.add_argument("--yes", action="store_true", help="confirma llamadas pagas del Reflector")
    reflect.set_defaults(func=cmd_reflect)

    review = ace_sub.add_parser("review", help="lista reglas con estado, contadores y evidencia")
    review.add_argument("--playbook", default=DEFAULT_PLAYBOOK)
    review.set_defaults(func=cmd_review)

    approve_cmd = ace_sub.add_parser("approve", help="aprueba una regla propuesta (exige --by)")
    approve_cmd.add_argument("rule_id")
    approve_cmd.add_argument("--by", required=True, help="nombre de quien aprueba")
    approve_cmd.add_argument("--playbook", default=DEFAULT_PLAYBOOK)
    approve_cmd.set_defaults(func=cmd_approve)

    for name, handler, help_text in (
        ("reject", cmd_reject, "rechaza una regla propuesta"),
        ("retire", cmd_retire, "retira una regla aprobada del prompt"),
    ):
        p = ace_sub.add_parser(name, help=help_text)
        p.add_argument("rule_id")
        p.add_argument("--playbook", default=DEFAULT_PLAYBOOK)
        p.set_defaults(func=handler)

    report = ace_sub.add_parser("report", help="antes/después en test con IC pareado")
    report.add_argument("--before", required=True, help="evaluación sin playbook (carpeta o report.json)")
    report.add_argument("--after", required=True, help="evaluación con playbook (carpeta o report.json)")
    report.add_argument("--playbook", default=DEFAULT_PLAYBOOK)
    report.add_argument("--model", required=True, help="modelo candidato a comparar")
    report.add_argument("--out", default="ace.json")
    report.add_argument("--seed", type=int, default=0)
    report.add_argument("--reflector-source", help="origen del Reflector (synthetic, ollama:..., live:...)")
    report.add_argument("--update-counters", action="store_true", help="suma ayudó/dañó a las reglas evaluadas")
    report.set_defaults(func=cmd_report)

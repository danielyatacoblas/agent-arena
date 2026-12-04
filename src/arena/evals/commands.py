"""Subcomandos de evaluación.

- ``arena eval``: corre suites en varios modelos, con checks y juez de otra familia.
- ``arena label``: etiquetado humano a ciegas de una muestra estratificada.
- ``arena judge-report``: acuerdo juez-humano (kappa), sesgo de posición y de longitud.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from arena.evals.bias import judge_agreement
from arena.evals.fake import SyntheticCandidate, SyntheticJudge
from arena.evals.judge.llm import LLMJudge
from arena.evals.judge.routing import judge_for
from arena.evals.labels import LabelStore, label_interactive
from arena.evals.models import EvalReport, EvalTask, Suite
from arena.evals.runner import load_report as _load_report
from arena.evals.runner import new_eval_id, run_eval, save_report
from arena.providers.base import Provider
from arena.providers.pricing import PriceTable
from arena.providers.registry import PAID_PROVIDERS, Mode, make_candidate
from arena.providers.replay import Cassette, RecordingProvider, ReplayProvider
from arena.trace.store import TraceStore

DEFAULT_MODELS = "claude-haiku-5-5,gemini-3.5-flash-lite,deepseek-v4.1-flash-maas"


def _csv(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def load_eval_tasks(
    names: Sequence[str] | None, split: str | None, ids: Sequence[str] | None, limit: int | None
) -> tuple[list[Suite], list[EvalTask]]:
    """Carga suites y filtra tareas. Import diferido: las suites las mantiene otra área."""
    suites_mod = importlib.import_module("arena.evals.suites")
    suites: list[Suite] = suites_mod.load_suites(list(names) if names else None)
    tasks: list[EvalTask] = suites_mod.select_tasks(suites, split=split, ids=ids or None, limit_per_suite=limit)
    return suites, tasks


def load_playbook(path: str, include_proposed: bool) -> list[str]:
    from arena.learn.models import Playbook

    playbook = Playbook.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    texts = playbook.active_texts()
    if include_proposed:
        proposed = [r.text for r in playbook.rules if r.status == "proposed"]
        if proposed:
            print(
                f"ADVERTENCIA: se incluyen {len(proposed)} reglas PROPUESTAS sin aprobación humana.",
                file=sys.stderr,
            )
        texts += proposed
    return texts


def _replay_provider(cassette: Cassette, model: str, prices: PriceTable, cache: dict[str, Provider]) -> Provider:
    """Proveedor de replay; el nombre sale del cassette (sirve también para cassettes sintéticos)."""
    name = next((r.provider for items in cassette.entries.values() for r in items if r.model == model), None)
    if name is None:
        name = prices.provider_for(model)
    if name not in cache:
        cache[name] = ReplayProvider(cassette, name)
    return cache[name]


def _live_provider(model: str, prices: PriceTable, allow_spend: bool) -> Provider:
    if prices.provider_for(model) == "ollama":
        return make_candidate(model, "ollama", prices)
    return make_candidate(model, "live", prices, allow_spend=allow_spend)


def _fmt_cost(values: Sequence[float | None]) -> str:
    if any(v is None for v in values):
        return "-"
    return f"{sum(v for v in values if v is not None):.6f}"


def format_report(report: EvalReport) -> str:
    from arena.cli import _table  # pyright: ignore[reportPrivateUsage]

    m = report.manifest
    rows: list[list[str]] = []
    for model in m.models:
        scores = [s for s in report.scores if s.model_id == model]
        if not scores:
            continue
        mean_score = sum(s.final_score for s in scores) / len(scores)
        pass_rate = sum(1 for s in scores if s.passed) / len(scores)
        judged = sum(1 for s in scores if s.judge is not None)
        rows.append(
            [
                model,
                ",".join(sorted({s.source for s in scores})),
                str(len(scores)),
                f"{mean_score:.3f}",
                f"{pass_rate:.0%}",
                _fmt_cost([s.cost_usd for s in scores]),
                m.judges.get(model, "-"),
                str(judged),
            ]
        )
    headers = ["modelo", "fuente", "tareas", "puntaje_medio", "aprobadas", "costo_usd", "juez", "juzgadas"]
    out = _table(headers, rows)
    if report.pairwise:
        inconsistent = sum(1 for p in report.pairwise if p.inconsistent)
        out += f"\npares: {len(report.pairwise)} · inconsistentes al invertir el orden: {inconsistent}"
    if any("synthetic" in src for src in m.sources.values()):
        out += "\nAVISO: hay fuentes 'synthetic' (fixtures, no mediciones de modelos reales)."
    return out


def cmd_eval(args: argparse.Namespace, prices: PriceTable) -> int:
    mode: Mode = args.mode
    models = _csv(args.models) or _csv(DEFAULT_MODELS)
    available_judges = _csv(args.judges)
    for model in [*models, *available_judges]:
        try:
            prices.provider_for(model)
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2
    try:
        judge_map = {m: judge_for(m, available_judges, prices) for m in models}
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    judge_models = sorted(set(judge_map.values()))

    paid = sorted({m for m in [*models, *judge_models] if prices.provider_for(m) in PAID_PROVIDERS})
    if mode in ("live", "ollama") and paid and not args.yes:
        print(
            "Esto hace llamadas pagas a: " + ", ".join(paid) + " (candidatos y jueces).\n"
            "Repite con --yes para confirmar, o usa --mode fake / --mode replay para probar gratis.",
            file=sys.stderr,
        )
        return 2
    if mode == "replay" and not args.cassette:
        print("--mode replay necesita --cassette", file=sys.stderr)
        return 2

    try:
        suites, tasks = load_eval_tasks(_csv(args.suites) or None, args.split, _csv(args.ids) or None, args.limit)
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not tasks:
        print("ninguna tarea coincide con el filtro", file=sys.stderr)
        return 2

    playbook: list[str] = []
    if args.playbook:
        playbook = load_playbook(args.playbook, args.include_proposed)

    candidates: list[tuple[Provider, str]]
    judge_providers: dict[str, Provider]
    try:
        if mode == "fake":
            expected: dict[str, Any] = {t.prompt: t.expected for t in tasks if t.expected is not None}
            synth_cand = SyntheticCandidate(seed=args.seed, expected_by_prompt=expected)
            synth_judge = SyntheticJudge(seed=args.seed)
            candidates = [(synth_cand, m) for m in models]
            judge_providers = {j: synth_judge for j in judge_models}
        elif mode == "replay":
            cassette_in = Cassette.load(args.cassette)
            cache: dict[str, Provider] = {}
            candidates = [(_replay_provider(cassette_in, m, prices, cache), m) for m in models]
            judge_providers = {j: _replay_provider(cassette_in, j, prices, cache) for j in judge_models}
        else:
            candidates = [(make_candidate(m, mode, prices, allow_spend=args.yes), m) for m in models]
            judge_providers = {j: _live_provider(j, prices, args.yes) for j in judge_models}
    except (ValueError, PermissionError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    recording: Cassette | None = None
    if args.record:
        if mode == "replay":
            print("--record no se combina con --mode replay", file=sys.stderr)
            return 2
        recording = Cassette.load(args.record)
        wrapped: dict[int, Provider] = {}

        def wrap(p: Provider) -> Provider:
            if id(p) not in wrapped:
                wrapped[id(p)] = RecordingProvider(p, recording)
            return wrapped[id(p)]

        candidates = [(wrap(p), m) for p, m in candidates]
        judge_providers = {j: wrap(p) for j, p in judge_providers.items()}

    judges = {j: LLMJudge(p, j, prices) for j, p in judge_providers.items()}

    def judge_for_model(model: str) -> tuple[LLMJudge, str]:
        jm = judge_map[model]
        return judges[jm], jm

    eval_id = new_eval_id()
    out_dir = Path(args.out or Path("runs") / "evals" / eval_id)
    report = asyncio.run(
        run_eval(
            suites,
            candidates,
            prices,
            judge_for_model=judge_for_model,
            mode=mode,
            seed=args.seed,
            store_dir=out_dir,
            playbook=playbook,
            tasks=tasks,
            concurrency=args.concurrency,
            pairwise=args.pairwise,
            cassette=args.cassette if mode == "replay" else args.record,
            eval_id=eval_id,
        )
    )
    if recording is not None:
        recording.save(args.record)
    target = save_report(report, out_dir)
    print(f"evaluación {eval_id} · {len(tasks)} tareas x {len(models)} modelos · modo {mode}")
    print(format_report(report))
    print(f"reporte en {target.resolve()} · trazas en {out_dir.resolve()}")
    return 0


def cmd_label(args: argparse.Namespace, _prices: PriceTable) -> int:
    report = _load_report(args.eval)
    runs = {r.run_id: r for r in TraceStore(args.eval).load_jsonl()}
    tasks_by_id: dict[str, EvalTask] | None = None
    try:
        suites, _ = load_eval_tasks(list(report.manifest.suites) or None, None, None, None)
        tasks_by_id = {t.id: t for s in suites for t in s.tasks}
    except (ImportError, ValueError, FileNotFoundError):
        tasks_by_id = None  # sin prompts: se muestra solo la respuesta
    store = LabelStore(args.labels or Path(args.eval) / "labels.jsonl")
    saved = label_interactive(report, runs, store, args.labeler, args.n, tasks_by_id=tasks_by_id, seed=args.seed)
    print(f"{saved} etiquetas guardadas en {store.path}")
    return 0


def cmd_judge_report(args: argparse.Namespace, _prices: PriceTable) -> int:
    report = _load_report(args.eval)
    labels = LabelStore(args.labels or Path(args.eval) / "labels.jsonl").load()
    self_pref = _load_report(args.self_pref) if args.self_pref else None
    agreement = judge_agreement(report, labels, seed=args.seed, self_pref_report=self_pref)
    out = Path(args.out or Path(args.eval) / "judge_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agreement.model_dump(mode="json"), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"estado: {agreement.status} · etiquetas: {agreement.n_labels} · jueces: {', '.join(agreement.judge_models)}")
    if agreement.kappa is not None and agreement.kappa_ci is not None:
        low, high = agreement.kappa_ci
        print(f"kappa {agreement.kappa:.3f} (IC95 {low:.3f} a {high:.3f}) · confiable: {agreement.reliable}")
    for note in agreement.notes:
        print(f"- {note}")
    print(f"auditoría en {out.resolve()}")
    return 0


def register(sub: Any) -> None:
    ev = sub.add_parser("eval", help="corre suites de evaluación con checks y juez")
    ev.add_argument("--suites", help="suites por coma (agente,extraccion,rag,instrucciones); vacío = todas")
    ev.add_argument("--split", choices=["dev", "test"])
    ev.add_argument("--ids", help="ids de tarea por coma")
    ev.add_argument("--limit", type=int, help="máximo de tareas por suite")
    ev.add_argument("--models", default=DEFAULT_MODELS, help="ids por coma; ollama/<modelo> = local")
    ev.add_argument("--mode", choices=["fake", "ollama", "replay", "live"], default="live")
    ev.add_argument("--judges", help="jueces disponibles por coma (siempre de otra familia que el candidato)")
    ev.add_argument("--cassette", help="cassette para --mode replay")
    ev.add_argument("--record", help="graba candidatos y jueces en este cassette")
    ev.add_argument("--playbook", help="YAML de reglas ACE (se usan las aprobadas)")
    ev.add_argument("--include-proposed", action="store_true", help="usa también reglas propuestas (aviso)")
    ev.add_argument("--pairwise", action="store_true", help="compara pares en orden A/B y B/A")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--concurrency", type=int, default=4)
    ev.add_argument("--out", help="carpeta de salida (report.json + trazas); por defecto runs/evals/<id>")
    ev.add_argument("--yes", action="store_true", help="confirma llamadas pagas")
    ev.set_defaults(func=cmd_eval)

    lb = sub.add_parser("label", help="etiquetado humano a ciegas de una evaluación")
    lb.add_argument("--eval", required=True, help="carpeta de la evaluación (report.json)")
    lb.add_argument("--labeler", required=True, help="nombre de quien etiqueta")
    lb.add_argument("--n", type=int, default=60)
    lb.add_argument("--labels", help="JSONL de etiquetas; por defecto <eval>/labels.jsonl")
    lb.add_argument("--seed", type=int, default=0)
    lb.set_defaults(func=cmd_label)

    jr = sub.add_parser("judge-report", help="acuerdo juez-humano y sesgos del juez")
    jr.add_argument("--eval", required=True, help="carpeta de la evaluación (report.json)")
    jr.add_argument("--labels", help="JSONL de etiquetas; por defecto <eval>/labels.jsonl")
    jr.add_argument("--self-pref", help="report.json de la misma evaluación con juez de la misma familia")
    jr.add_argument("--out", help="JSON de salida; por defecto <eval>/judge_report.json")
    jr.add_argument("--seed", type=int, default=0)
    jr.set_defaults(func=cmd_judge_report)

"""Subcomando ``arena demo <acción>``. Cada acción se registra con ``add_<acción>(demo_sub)``.

Para sumar ``arena demo record`` basta definir ``add_record`` y agregarlo a ``DEMO_SUBCOMMANDS``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from arena.demo.export import ExportError, export_demo
from arena.providers.pricing import PriceTable

if TYPE_CHECKING:
    # Solo para tipos: ``_SubParsersAction`` no es subscriptable en tiempo de ejecución.
    SubParsers = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]
DEFAULT_OUT = "demo/export"


def cmd_demo_export(args: argparse.Namespace, prices: PriceTable) -> int:
    try:
        manifest = export_demo(
            args.eval,
            args.out,
            prices,
            ace_path=args.ace,
            agreement_path=args.agreement,
            extra_eval_dirs=args.extra_eval or [],
        )
    except (ExportError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"demo exportada: {manifest}")
    return 0


def add_export(demo_sub: SubParsers) -> None:
    exp = demo_sub.add_parser("export", help="escribe demo/export/ para la plataforma del portafolio")
    exp.add_argument("--eval", required=True, help="carpeta de la evaluación (report.json + runs.jsonl)")
    exp.add_argument("--extra-eval", action="append", help="otra evaluación a sumar (p. ej. '+ reglas ACE')")
    exp.add_argument("--ace", help="AceReport JSON (sin él, ace.json queda pendiente)")
    exp.add_argument("--agreement", help="JudgeAgreement JSON (sin él, pending_labels)")
    exp.add_argument("--out", default=DEFAULT_OUT, help=f"carpeta de salida (por defecto {DEFAULT_OUT})")
    exp.set_defaults(func=cmd_demo_export)


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def cmd_demo_record(args: argparse.Namespace, prices: PriceTable) -> int:
    from arena.cli import main as cli_main
    from arena.demo.record import RecordPlan, commands, run_plan

    plan = RecordPlan(
        work=Path(args.work),
        export=Path(args.out),
        cassette=Path(args.cassette),
        mode=args.mode,
        models=_split(args.models),
        judges=_split(args.judges),
        ace_model=args.ace_model,
        reflector=args.reflector,
        limit=args.limit,
        dev_limit=args.dev_limit,
        seed=args.seed,
        concurrency=args.concurrency,
        from_step=args.from_step,
    )
    if args.dry_run:
        for name, argv in commands(plan):
            print(f"{name}: arena {' '.join(argv)}")
        return 0
    extra = ["--pricing", args.pricing] if getattr(args, "pricing", None) else []
    return run_plan(plan, lambda argv: cli_main([*extra, *argv]))


def add_record(demo_sub: SubParsers) -> None:
    from arena.demo.record import DEFAULT_ACE_MODEL, DEFAULT_JUDGES, DEFAULT_MODELS, DEFAULT_REFLECTOR

    rec = demo_sub.add_parser(
        "record", help="corre el demo completo (Ollama local, gratis) y lo exporta; nunca usa APIs pagas"
    )
    rec.add_argument("--mode", choices=["ollama", "fake"], default="ollama")
    rec.add_argument("--models", default=",".join(DEFAULT_MODELS), help="candidatos ollama/<modelo>[?variante]")
    rec.add_argument("--judges", default=",".join(DEFAULT_JUDGES), help="jueces disponibles (otra familia)")
    rec.add_argument("--ace-model", default=DEFAULT_ACE_MODEL)
    rec.add_argument("--reflector", default=DEFAULT_REFLECTOR)
    rec.add_argument("--limit", type=int, default=2, help="tareas test por suite")
    rec.add_argument("--dev-limit", type=int, default=3, help="tareas dev por suite para ACE")
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--concurrency", type=int, default=1, help="1 = un modelo a la vez (mejor en una sola GPU)")
    rec.add_argument("--work", default="demo/work", help="evaluaciones intermedias y playbook")
    rec.add_argument("--cassette", default="cassettes/demo.json")
    rec.add_argument("--out", default=DEFAULT_OUT)
    rec.add_argument("--from-step", type=int, default=1, help="retoma desde el paso N (los previos quedan en --work)")
    rec.add_argument("--dry-run", action="store_true", help="solo muestra los comandos")
    rec.set_defaults(func=cmd_demo_record)


DEMO_SUBCOMMANDS: list[Callable[[SubParsers], None]] = [add_export, add_record]


def add_demo_parser(sub: SubParsers) -> SubParsers:
    """Crea ``arena demo`` y devuelve sus subparsers (para registrar más acciones)."""
    demo = sub.add_parser("demo", help="exporta o graba la demo del portafolio")
    return demo.add_subparsers(dest="demo_command", required=True)


def register(sub: SubParsers) -> None:
    demo_sub = add_demo_parser(sub)
    for add in DEMO_SUBCOMMANDS:
        add(demo_sub)

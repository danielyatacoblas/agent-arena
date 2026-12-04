"""Subcomandos ``arena leaderboard`` y ``arena verify``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from arena.leaderboard.build import DEFAULT_PENDING, REFERENCE_MODEL, build_leaderboard, load_eval
from arena.leaderboard.export import FORMATS, parse_formats, write_all
from arena.leaderboard.verify import verify
from arena.providers.pricing import PriceTable

if TYPE_CHECKING:
    # Solo para tipos: ``_SubParsersAction`` no es subscriptable en tiempo de ejecución.
    SubParsers = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]


def _split(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def cmd_leaderboard(args: argparse.Namespace, prices: PriceTable) -> int:
    try:
        formats = parse_formats(args.formats)
        report, runs = load_eval(args.eval)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    lb = build_leaderboard(
        report,
        runs,
        prices,
        pending_models=_split(args.pending),
        reference_model=args.reference,
        config_label=args.label,
    )
    out = Path(args.out or args.eval)
    for path in write_all(lb, out, formats):
        print(f"escrito {path}")
    measured = sum(1 for r in lb.rows if r.status == "measured")
    print(f"{measured} candidatos medidos · {len(lb.rows) - measured} pendientes de corrida real")
    return 0


def cmd_verify(args: argparse.Namespace, prices: PriceTable) -> int:
    try:
        result = verify(args.eval, args.cassette, prices)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if result.ok:
        print("verificado: la reproducción da el mismo leaderboard")
        return 0
    print(f"{len(result.differences)} diferencias:", file=sys.stderr)
    for diff in result.differences:
        print(f"  - {diff}", file=sys.stderr)
    return 1


def register(sub: SubParsers) -> None:
    lb = sub.add_parser("leaderboard", help="arma el leaderboard de una evaluación (json, csv, md, html)")
    lb.add_argument("--eval", required=True, help="carpeta de la evaluación (report.json + runs.jsonl)")
    lb.add_argument("--out", help="carpeta de salida (por defecto, la de --eval)")
    lb.add_argument("--formats", default=",".join(FORMATS), help=f"por coma: {','.join(FORMATS)}")
    lb.add_argument("--pending", default=",".join(DEFAULT_PENDING), help="modelos a mostrar como pendientes")
    lb.add_argument("--reference", default=REFERENCE_MODEL, help="modelo para el costo equivalente (estimación)")
    lb.add_argument("--label", default=None, help="etiqueta de variante (p. ej. 'reglas ACE')")
    lb.set_defaults(func=cmd_leaderboard)

    ver = sub.add_parser("verify", help="reproduce la evaluación en replay y compara el leaderboard")
    ver.add_argument("--eval", required=True, help="carpeta con report.json y leaderboard.json")
    ver.add_argument("--cassette", required=True, help="cassette grabado de la corrida")
    ver.set_defaults(func=cmd_verify)

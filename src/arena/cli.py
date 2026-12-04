"""CLI ``arena``.

- ``arena prices``: tabla de precios cargada, con fuente y estado de verificación.
- ``arena run --task T --models a,b,c``: corre la tarea lado a lado y guarda trazas.
  Sin ``--yes`` no hace llamadas pagas. ``--fake`` usa un proveedor guionado, sin red.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from arena.agent.loop import run_side_by_side
from arena.agent.tasks import load_task
from arena.providers.base import Provider
from arena.providers.fake import ScriptedProvider, reservas_demo_script
from arena.providers.pricing import PriceTable, load_pricing
from arena.providers.registry import PAID_PROVIDERS, Mode, make_candidate
from arena.providers.replay import Cassette, RecordingProvider
from arena.trace.schema import RunTrace
from arena.trace.store import TraceStore

DEFAULT_MODELS = "claude-haiku-5-5,gemini-3.5-flash-lite,deepseek-v4.1-flash-maas"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    sep = "  ".join("-" * w for w in widths)
    body = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join([line, sep, *body])


def _fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_runs(runs: Sequence[RunTrace]) -> str:
    headers = [
        "modelo",
        "proveedor",
        "estado",
        "pasos",
        "tools",
        "tok_in",
        "caché(l/e)",
        "tok_out(raz)",
        "costo_usd",
        "ttft_ms",
        "latencia_ms",
    ]
    rows: list[list[str]] = []
    for run in runs:
        t = run.tokens
        cost = "-" if run.cost_usd is None else f"{run.cost_usd:.6f}" + ("" if run.price_verified else "*")
        rows.append(
            [
                run.model_id,
                run.provider,
                run.status,
                str(len(run.steps)),
                str(run.tool_call_count),
                str(t["in"]),
                f"{t['cache_read']}/{t['cache_write']}",
                f"{t['out']}({t['reasoning']})",
                cost,
                _fmt(run.first_ttft_ms),
                _fmt(run.latency_ms),
            ]
        )
    out = _table(headers, rows)
    if any(not r.price_verified for r in runs):
        out += "\n* precio sin verificar en la fuente oficial (ver pricing.toml)"
    return out


def cmd_prices(prices: PriceTable) -> int:
    rows = [
        [
            p.model,
            p.provider,
            f"{p.base.input:.2f}",
            f"{p.base.output:.2f}",
            "-" if p.base.cache_read is None else f"{p.base.cache_read:.3f}",
            "sí" if p.verified else "NO",
            p.checked,
        ]
        for p in prices.models.values()
    ]
    headers = ["modelo", "proveedor", "entrada", "salida", "caché_lect", "verificado", "consultado"]
    print(_table(headers, rows))
    print("USD por 1M de tokens. Fuentes en src/arena/data/pricing.toml")
    return 0


def _prices_handler(_args: argparse.Namespace, prices: PriceTable) -> int:
    return cmd_prices(prices)


def cmd_run(args: argparse.Namespace, prices: PriceTable) -> int:
    task = load_task(args.task)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        try:
            prices.provider_for(model)  # falla temprano si el modelo no está en la tabla
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2

    mode: Mode = "fake" if args.fake else args.mode
    paid = [m for m in models if prices.provider_for(m) in PAID_PROVIDERS]
    if mode == "live" and paid and not args.yes:
        print(
            "Esto hace llamadas pagas a: " + ", ".join(paid) + ".\n"
            "Repite con --yes para confirmar, o usa --fake / --mode ollama para probar gratis.",
            file=sys.stderr,
        )
        return 2

    pairs: list[tuple[Provider, str]]
    if mode == "fake":
        pairs = [(ScriptedProvider(reservas_demo_script(), realtime=True), m) for m in models]
    else:
        try:
            pairs = [
                (make_candidate(m, mode, prices, cassette_path=args.cassette, allow_spend=args.yes), m) for m in models
            ]
        except (ValueError, PermissionError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

    cassette: Cassette | None = None
    if args.record:
        if mode not in ("live", "ollama"):
            print("--record solo graba corridas reales (live u ollama)", file=sys.stderr)
            return 2
        cassette = Cassette.load(args.record)
        pairs = [(RecordingProvider(p, cassette), m) for p, m in pairs]

    runs = asyncio.run(run_side_by_side(pairs, task, prices))
    if cassette is not None:
        cassette.save(args.record)
    store = TraceStore(args.out)
    for run in runs:
        store.save(run)
    print(f"tarea {task.id} · {len(runs)} corridas · trazas en {Path(args.out).resolve()}")
    print(format_runs(runs))
    for run in runs:
        detail = run.error or run.final_text.replace("\n", " ")
        print(f"\n[{run.model_id}] {run.status} ({run.source}): {detail[:300]}")
    return 0


Handler = Callable[[argparse.Namespace, PriceTable], int]

# Cada área registra sus subcomandos con ``register(sub)`` y ``set_defaults(func=handler)``.
COMMAND_MODULES = (
    "arena.evals.commands",
    "arena.learn.commands",
    "arena.leaderboard.commands",
    "arena.demo.commands",
    "arena.web.commands",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arena", description="Agent Arena: agentes lado a lado.")
    parser.add_argument("--pricing", help="ruta a un pricing.toml alternativo")
    sub = parser.add_subparsers(dest="command", required=True)
    prices_cmd = sub.add_parser("prices", help="muestra la tabla de precios")
    prices_cmd.set_defaults(func=_prices_handler)
    run = sub.add_parser("run", help="corre una tarea en varios modelos lado a lado")
    run.add_argument("--task", required=True, help="ruta al YAML de la tarea")
    run.add_argument("--models", default=DEFAULT_MODELS, help="ids por coma; ollama/<modelo> = local")
    run.add_argument("--mode", choices=["live", "ollama", "replay"], default="live")
    run.add_argument("--cassette", help="cassette para --mode replay")
    run.add_argument("--record", help="graba las respuestas en este cassette (live u ollama)")
    run.add_argument("--out", default="runs", help="carpeta de trazas (JSONL + SQLite)")
    run.add_argument("--yes", action="store_true", help="confirma llamadas pagas")
    run.add_argument("--fake", action="store_true", help="proveedor guionado, sin red ni costo")
    run.set_defaults(func=cmd_run)
    for module_name in COMMAND_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and module_name.startswith(exc.name):
                continue  # área todavía sin comandos
            raise
        module.register(sub)
    return parser


def _utf8_output() -> None:
    # En Windows, la salida redirigida usa cp1252 y rompe tildes y separadores.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(ValueError, OSError):
                reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    args = build_parser().parse_args(argv)
    prices = load_pricing(args.pricing)
    handler: Handler = args.func
    return handler(args, prices)


if __name__ == "__main__":
    raise SystemExit(main())

"""Subcomando ``arena web``: levanta la UI local con uvicorn."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from arena.providers.pricing import PriceTable
from arena.web.limits import WEB_MODES

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def register(sub: Any) -> None:
    """Registra ``web`` en los subparsers de ``arena`` (``argparse._SubParsersAction``)."""
    parser: argparse.ArgumentParser = sub.add_parser("web", help="UI web local: modelos lado a lado en vivo")
    parser.add_argument("--host", default="127.0.0.1", help="interfaz (por defecto solo local)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--store", default="runs", help="carpeta de trazas (JSONL + SQLite) y gasto diario")
    parser.add_argument("--cassette", help="cassette para el modo replay")
    parser.add_argument("--leaderboard", help="leaderboard.json a mostrar")
    parser.add_argument("--ace", help="ace.json (antes/después del bucle de aprendizaje) a mostrar")
    parser.add_argument(
        "--mode",
        choices=list(WEB_MODES),
        help="modo por defecto del formulario (replay si hay cassette, si no sintético); live requiere ARENA_MODE=live",
    )
    parser.set_defaults(func=cmd_web)


def cmd_web(args: argparse.Namespace, prices: PriceTable) -> int:
    import uvicorn

    from arena.web.app import create_app

    if args.host not in LOCAL_HOSTS:
        print(f"Aviso: la UI queda expuesta en {args.host}; los límites por IP siguen activos.", file=sys.stderr)
    app = create_app(
        store_dir=args.store,
        cassette_path=args.cassette,
        leaderboard_path=args.leaderboard,
        ace_path=args.ace,
        mode=args.mode,
        prices=prices,
    )
    print(f"Agent Arena en http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0

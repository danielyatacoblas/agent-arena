"""Exporta el leaderboard a JSON, CSV, Markdown y una página HTML estática autocontenida."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from arena.leaderboard.build import PENDING_NOTE, Leaderboard, LeaderboardRow

FORMATS = ("json", "csv", "md", "html")
_EXT = {"json": "json", "csv": "csv", "md": "md", "html": "html"}
PENDING_BADGE = "pendiente de corrida real"


def dumps(data: object) -> str:
    """JSON determinista (claves ordenadas, UTF-8 legible)."""
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def to_json(lb: Leaderboard) -> str:
    return dumps(lb.model_dump(mode="json"))


def _num(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _usd(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.1f}%"


def _ci(row: LeaderboardRow) -> str:
    if row.score_ci is None:
        return ""
    return f"[{row.score_ci[0]:.3f}, {row.score_ci[1]:.3f}]"


def _status(row: LeaderboardRow) -> str:
    return "medido" if row.status == "measured" else PENDING_BADGE


CSV_HEADERS = (
    "rank",
    "candidate_id",
    "model_id",
    "config_label",
    "eval_id",
    "provider",
    "source",
    "status",
    "n_tasks",
    "mean_score",
    "score_ci_low",
    "score_ci_high",
    "pass_rate",
    "by_suite",
    "cost_usd_total",
    "cost_per_success",
    "cost_usd_equivalent_reference_estimacion",
    "latency_ms_p50",
    "latency_ms_p90",
    "ttft_ms_p50",
    "judge_model",
    "note",
)


def _rank(rows: Sequence[LeaderboardRow], row: LeaderboardRow) -> str:
    measured = [r.candidate_id for r in rows if r.status == "measured"]
    return str(measured.index(row.candidate_id) + 1) if row.status == "measured" else ""


def to_csv(lb: Leaderboard) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_HEADERS)
    for row in lb.rows:
        by_suite = "" if row.by_suite is None else ";".join(f"{k}={v:.3f}" for k, v in row.by_suite.items())
        writer.writerow(
            [
                _rank(lb.rows, row),
                row.candidate_id,
                row.model_id,
                row.config_label or "",
                row.eval_id or "",
                row.provider,
                row.source or "",
                "measured" if row.status == "measured" else f"pending_real_run ({PENDING_BADGE})",
                "" if row.n_tasks is None else str(row.n_tasks),
                _num(row.mean_score, 6),
                "" if row.score_ci is None else f"{row.score_ci[0]:.6f}",
                "" if row.score_ci is None else f"{row.score_ci[1]:.6f}",
                _num(row.pass_rate, 6),
                by_suite,
                _usd(row.cost_usd_total),
                _usd(row.cost_per_success),
                _usd(row.cost_usd_equivalent_reference),
                _num(row.latency_ms_p50, 1),
                _num(row.latency_ms_p90, 1),
                _num(row.ttft_ms_p50, 1),
                row.judge_model or "",
                row.note,
            ]
        )
    return buf.getvalue()


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ") or "-"


def to_markdown(lb: Leaderboard) -> str:
    headers = [
        "#",
        "Candidato",
        "Proveedor",
        "Origen",
        "Estado",
        "Tareas",
        "Puntaje medio",
        "IC 95%",
        "Aprobadas",
        "Costo real USD",
        "Costo por éxito",
        f"Costo equiv. USD ({lb.reference_label})",
        "Latencia p50/p90 ms",
        "TTFT p50 ms",
        "Juez",
        "Nota",
    ]
    lines = [
        f"# Leaderboard Agent Arena · {lb.eval_id}",
        "",
        f"Generado: {lb.generated_at} · modo {lb.manifest.mode} · semilla {lb.manifest.seed}",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in lb.rows:
        latency = "" if row.latency_ms_p50 is None else f"{_num(row.latency_ms_p50, 0)}/{_num(row.latency_ms_p90, 0)}"
        cells = [
            _rank(lb.rows, row),
            row.candidate_id,
            row.provider,
            row.source or "",
            _status(row),
            "" if row.n_tasks is None else str(row.n_tasks),
            _num(row.mean_score),
            _ci(row),
            _pct(row.pass_rate),
            _usd(row.cost_usd_total),
            _usd(row.cost_per_success),
            _usd(row.cost_usd_equivalent_reference),
            latency,
            _num(row.ttft_ms_p50, 0),
            row.judge_model or "",
            row.note,
        ]
        lines.append("| " + " | ".join(_md_cell(c) for c in cells) + " |")
    lines += ["", "## Notas", "", *(f"- {n}" for n in lb.notes)]
    if lb.price_sources:
        lines += ["", "## Fuentes de precio", ""]
        for model, src in lb.price_sources.items():
            verified = "verificado" if src.verified else "sin verificar"
            lines.append(f"- {model}: {src.url} (consultado {src.checked}, {verified})")
    return "\n".join(lines) + "\n"


def _environment() -> Environment:
    env = Environment(
        loader=PackageLoader("arena.leaderboard", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        keep_trailing_newline=True,
    )
    filters: dict[str, Any] = env.filters  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    filters.update(num=_num, usd=_usd, pct=_pct)
    return env


def to_html(lb: Leaderboard) -> str:
    template = _environment().get_template("leaderboard.html.j2")
    measured = [r for r in lb.rows if r.status == "measured"]
    pending = [r for r in lb.rows if r.status != "measured"]
    suites = sorted({s for r in measured for s in (r.by_suite or {})})
    return template.render(
        lb=lb,
        measured=measured,
        pending=pending,
        suites=suites,
        pending_badge=PENDING_BADGE,
        pending_note=PENDING_NOTE,
    )


_RENDER = {"json": to_json, "csv": to_csv, "md": to_markdown, "html": to_html}


def parse_formats(raw: str | Sequence[str]) -> list[str]:
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    formats = [f.strip().lower() for f in items if f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise ValueError(f"formato no soportado: {', '.join(unknown)}. Válidos: {', '.join(FORMATS)}")
    return list(dict.fromkeys(formats))


def write_all(lb: Leaderboard, out_dir: str | Path, formats: str | Sequence[str] = FORMATS) -> list[Path]:
    """Escribe ``leaderboard.<ext>`` en ``out_dir`` por cada formato. Devuelve las rutas."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in parse_formats(formats):
        path = out / f"leaderboard.{_EXT[fmt]}"
        path.write_text(_RENDER[fmt](lb), encoding="utf-8", newline="\n")
        written.append(path)
    return written

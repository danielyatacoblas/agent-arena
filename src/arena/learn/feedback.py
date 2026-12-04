"""Marcas sobre corridas (bien/mal + respuesta esperada opcional), guardadas en JSONL.

Las marcas son la entrada del Reflector. Solo se generan desde tareas ``dev``: el
split ``test`` queda reservado para medir antes/después y el Reflector nunca lo ve.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from arena.evals.models import EvalReport, Split, TaskScore
from arena.learn.models import FeedbackMark


def now_iso() -> str:
    """Fecha y hora UTC en ISO-8601, con segundos."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class FeedbackStore:
    """Archivo JSONL de marcas: una ``FeedbackMark`` por línea, solo se agrega."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def add(self, mark: FeedbackMark) -> None:
        self.add_many([mark])

    def add_many(self, marks: Iterable[FeedbackMark]) -> int:
        lines = [m.model_dump_json() for m in marks]
        if not lines:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return len(lines)

    def load(self) -> list[FeedbackMark]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [FeedbackMark.model_validate_json(line) for line in lines if line.strip()]


def failure_note(score: TaskScore) -> str:
    """Detalle de por qué falló la tarea: checks fallidos, estado de la corrida y juez."""
    parts: list[str] = []
    for check in score.checks:
        if not check.passed:
            label = check.name or check.type
            parts.append(f"check {label} falló" + (f": {check.detail}" if check.detail else ""))
    if score.run_status != "ok":
        parts.append(f"corrida terminó en estado {score.run_status}")
    if score.judge is not None:
        parts.append(f"juez {score.judge.raw_score}/5: {score.judge.reason}")
    if not parts:
        parts.append(f"puntaje final {score.final_score:.2f} bajo el umbral")
    return "; ".join(parts)


def marks_from_checks(
    report: EvalReport,
    *,
    split: Split = "dev",
    created_at: str | None = None,
) -> list[FeedbackMark]:
    """Marca ``bad`` cada tarea ``dev`` fallida del reporte (fuente ``checks``).

    Rechaza ``split="test"``: las marcas alimentan al Reflector y ``test`` es solo para medir.
    """
    if split != "dev":
        raise ValueError("las marcas solo salen de tareas dev: test se reserva para medir antes/después")
    stamp = created_at or now_iso()
    return [
        FeedbackMark(
            run_id=score.run_id,
            task_id=score.task_id,
            model_id=score.model_id,
            verdict="bad",
            note=failure_note(score),
            source="checks",
            created_at=stamp,
        )
        for score in report.scores
        if score.split == "dev" and not score.passed
    ]

"""Etiquetado humano a ciegas: la persona ve tarea y respuesta, nunca el puntaje del juez."""

from __future__ import annotations

import datetime as dt
import random
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

from arena.evals.models import EvalReport, EvalTask, HumanLabel, Label, TaskScore
from arena.trace.schema import RunTrace


class LabelStore:
    """Etiquetas en JSONL (una por línea, solo se agregan)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, label: HumanLabel) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(label.model_dump_json() + "\n")

    def load(self) -> list[HumanLabel]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [HumanLabel.model_validate_json(line) for line in lines if line.strip()]

    def labeled_keys(self, eval_id: str) -> set[tuple[str, str]]:
        return {(lb.task_id, lb.model_id) for lb in self.load() if lb.eval_id == eval_id}


def _tier(score: TaskScore) -> int:
    if score.judge is not None:
        return 0  # juzgada: es lo que se audita
    if score.judge_skipped_reason is not None:
        return 1  # con rúbrica pero sin veredicto
    return 2


def sample_for_labeling(report: EvalReport, n: int = 60, seed: int = 0) -> list[TaskScore]:
    """Muestra estratificada por suite x modelo (ronda entre estratos), juzgadas primero. Determinista."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[TaskScore]] = defaultdict(list)
    for score in sorted(report.scores, key=lambda s: (s.task_id, s.model_id)):
        strata[(score.suite, score.model_id)].append(score)
    queues: list[list[TaskScore]] = []
    for key in sorted(strata):
        items = strata[key]
        rng.shuffle(items)
        items.sort(key=_tier)  # sort estable: conserva el barajado dentro de cada nivel
        queues.append(items)
    picked: list[TaskScore] = []
    for tier in (0, 1, 2):
        progressed = True
        while progressed and len(picked) < n:
            progressed = False
            for queue in queues:
                if queue and _tier(queue[0]) == tier and len(picked) < n:
                    picked.append(queue.pop(0))
                    progressed = True
    return picked


def _console_input(prompt: str) -> str:
    return input(prompt)  # se resuelve al llamar: permite reemplazar ``input`` en tests


_CHOICES: dict[str, Label] = {"p": "pass", "f": "fail"}


def label_interactive(
    report: EvalReport,
    runs_by_id: Mapping[str, RunTrace],
    store: LabelStore,
    labeler: str,
    n: int,
    input_fn: Callable[[str], str] = _console_input,
    print_fn: Callable[[str], None] = print,
    *,
    tasks_by_id: Mapping[str, EvalTask] | None = None,
    seed: int = 0,
) -> int:
    """Pide p (aprueba), f (falla), s (saltar) o q (salir); texto tras la letra = nota.

    Muestra solo el prompt y la respuesta, NUNCA el puntaje ni la razón del juez.
    Devuelve cuántas etiquetas se guardaron.
    """
    eval_id = report.manifest.eval_id
    done = store.labeled_keys(eval_id)
    pending = [s for s in sample_for_labeling(report, n=n, seed=seed) if (s.task_id, s.model_id) not in done]
    saved = 0
    for index, score in enumerate(pending, start=1):
        run = runs_by_id.get(score.run_id)
        task = (tasks_by_id or {}).get(score.task_id)
        print_fn(f"\n[{index}/{len(pending)}] tarea {score.task_id} · suite {score.suite} · modelo {score.model_id}")
        print_fn("--- prompt ---")
        print_fn(task.prompt.strip() if task else "(prompt no disponible)")
        if task and task.rubric:
            print_fn("--- criterio ---")
            print_fn(task.rubric.strip())
        print_fn("--- respuesta ---")
        print_fn(run.final_text if run else "(traza no encontrada)")
        while True:
            raw = input_fn("¿Aprueba? [p]asa / [f]alla / [s]altar / [q] salir (texto extra = nota): ").strip()
            letter, _, note = raw.partition(" ")
            letter = letter.lower()
            if letter in ("p", "f", "s", "q"):
                break
            print_fn("Opción no válida.")
        if letter == "q":
            break
        if letter == "s":
            continue
        label = _CHOICES[letter]
        store.append(
            HumanLabel(
                eval_id=eval_id,
                task_id=score.task_id,
                model_id=score.model_id,
                run_id=score.run_id,
                label=label,
                labeler=labeler,
                labeled_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                note=note.strip(),
            )
        )
        saved += 1
    return saved

"""``arena demo record``: corre el demo completo y lo deja exportado para la plataforma.

Encadena los mismos comandos que una persona correría a mano, sin atajos:

1. ``eval`` del split ``test`` (pocas tareas por suite) con los candidatos y jueces de otra
   familia, grabando un cassette para poder reproducir y verificar después.
2. ``eval`` del split ``dev`` del modelo ACE -> ``ace marks`` -> ``ace reflect``: el Reflector
   propone reglas a partir de fallos de ``dev`` (nunca ve ``test``).
3. ``eval`` de ``test`` del mismo modelo con las reglas PROPUESTAS (``--include-proposed``).
   Se rotula como evaluación previa a la aprobación humana.
4. ``ace report`` (antes/después solo en ``test``), ``judge-report`` (sin etiquetas humanas
   queda ``pending_labels``), ``leaderboard`` y ``demo export``.

Modo ``ollama`` = salidas reales locales y gratis. Modo ``fake`` = fixtures sintéticos
(rotulados ``synthetic``) para probar la tubería. Nunca usa APIs pagas.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODELS = ("ollama/deepseek-r1:8b", "ollama/qwen3:4b?think=false", "ollama/llama3.2:3b")
DEFAULT_JUDGES = ("ollama/llama3.2:3b", "ollama/qwen3:4b?think=false")
DEFAULT_ACE_MODEL = "ollama/qwen3:4b?think=false"
# qwen3:4b con think=false sigue razonando en el texto y agota max_tokens antes del JSON;
# llama3.2:3b devuelve el JSON directo.
DEFAULT_REFLECTOR = "ollama/llama3.2:3b"

CliMain = Callable[[Sequence[str]], int]


@dataclass
class RecordPlan:
    work: Path
    export: Path
    cassette: Path
    mode: str = "ollama"
    models: Sequence[str] = DEFAULT_MODELS
    judges: Sequence[str] = DEFAULT_JUDGES
    ace_model: str = DEFAULT_ACE_MODEL
    reflector: str = DEFAULT_REFLECTOR
    limit: int = 2
    dev_limit: int = 3
    seed: int = 0
    concurrency: int = 1
    from_step: int = 1
    steps_done: list[str] = field(default_factory=list[str])

    @property
    def leaderboard_eval(self) -> Path:
        return self.work / "eval-test"

    @property
    def dev_eval(self) -> Path:
        return self.work / "ace-dev"

    @property
    def ace_eval(self) -> Path:
        return self.work / "ace-test"

    @property
    def playbook(self) -> Path:
        return self.work / "playbook.yaml"


def commands(plan: RecordPlan) -> list[tuple[str, list[str]]]:
    """Lista de pasos (nombre, argv de ``arena``). Pública para poder revisarla con ``--dry-run``."""
    common = ["--mode", plan.mode, "--seed", str(plan.seed), "--concurrency", str(plan.concurrency)]
    judges = ",".join(plan.judges)
    w = plan.work
    return [
        (
            "evaluación test (leaderboard)",
            [
                "eval",
                *common,
                "--split",
                "test",
                "--limit",
                str(plan.limit),
                "--models",
                ",".join(plan.models),
                "--judges",
                judges,
                "--record",
                str(plan.cassette),
                "--out",
                str(plan.leaderboard_eval),
            ],
        ),
        (
            "evaluación dev del modelo ACE",
            [
                "eval",
                *common,
                "--split",
                "dev",
                "--limit",
                str(plan.dev_limit),
                "--models",
                plan.ace_model,
                "--judges",
                judges,
                "--out",
                str(plan.dev_eval),
            ],
        ),
        ("marcas desde checks", ["ace", "marks", "--eval", str(plan.dev_eval), "--out", str(w / "feedback.jsonl")]),
        (
            "Reflector propone reglas",
            [
                "ace",
                "reflect",
                "--eval",
                str(plan.dev_eval),
                "--feedback",
                str(w / "feedback.jsonl"),
                "--reflector",
                plan.reflector,
                "--mode",
                plan.mode,
                "--playbook",
                str(plan.playbook),
            ],
        ),
        (
            "evaluación test con reglas propuestas",
            [
                "eval",
                *common,
                "--split",
                "test",
                "--limit",
                str(plan.limit),
                "--models",
                plan.ace_model,
                "--judges",
                judges,
                "--playbook",
                str(plan.playbook),
                "--include-proposed",
                "--out",
                str(plan.ace_eval),
            ],
        ),
        (
            "reporte ACE (antes/después en test)",
            [
                "ace",
                "report",
                "--before",
                str(plan.leaderboard_eval),
                "--after",
                str(plan.ace_eval),
                "--playbook",
                str(plan.playbook),
                "--model",
                plan.ace_model,
                "--out",
                str(w / "ace.json"),
            ],
        ),
        (
            "auditoría del juez",
            ["judge-report", "--eval", str(plan.leaderboard_eval), "--out", str(w / "judge_agreement.json")],
        ),
        ("leaderboard", ["leaderboard", "--eval", str(plan.leaderboard_eval)]),
        (
            "exportar demo",
            [
                "demo",
                "export",
                "--eval",
                str(plan.leaderboard_eval),
                "--extra-eval",
                str(plan.ace_eval),
                "--ace",
                str(w / "ace.json"),
                "--agreement",
                str(w / "judge_agreement.json"),
                "--out",
                str(plan.export),
            ],
        ),
    ]


def _has_rules(playbook: Path) -> bool:
    from arena.learn.playbook import load_playbook

    return playbook.exists() and bool(load_playbook(playbook).rules)


def run_plan(plan: RecordPlan, cli_main: CliMain, *, log: Callable[[str], None] = print) -> int:
    """Corre los pasos en orden. Se detiene en el primero que falle y dice cuál."""
    steps = commands(plan)
    plan.work.mkdir(parents=True, exist_ok=True)
    if not 1 <= plan.from_step <= len(steps):
        log(f"--from-step debe estar entre 1 y {len(steps)}")
        return 2
    for index, (name, argv) in enumerate(steps, start=1):
        if index < plan.from_step:
            log(f"[{index}/{len(steps)}] {name}: omitido (--from-step {plan.from_step})")
            continue
        log(f"[{index}/{len(steps)}] {name}: arena {' '.join(argv)}")
        started = time.monotonic()
        code = cli_main(argv)
        log(f"[{index}/{len(steps)}] {name}: código {code} en {time.monotonic() - started:.1f} s")
        if code != 0:
            log(f"Falló el paso '{name}'. Corrige y vuelve a correr; los pasos previos quedan en {plan.work}.")
            return code
        plan.steps_done.append(name)
        if argv[:2] == ["ace", "reflect"] and not _has_rules(plan.playbook):
            log(
                f"El Reflector no propuso reglas en {plan.playbook}: el antes/después de ACE no tendría "
                "qué medir. Prueba otro --reflector y repite con --from-step "
                f"{index}."
            )
            return 3
    log(f"Demo lista en {plan.export}. Cassette para replay y verify: {plan.cassette}")
    return 0

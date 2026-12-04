"""Tareas de agente en YAML. Formato mínimo de las semanas 1-2; las suites llegan en la semana 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class AgentTask(BaseModel):
    id: str
    suite: str = "agente"
    split: Literal["dev", "test"] = "dev"
    env: str = "none"
    system: str
    prompt: str
    # Fallos inyectados: nombre de tool -> números de llamada (1, 2, ...) que fallan.
    faults: dict[str, list[int]] = Field(default_factory=dict[str, list[int]])
    max_steps: int = 6
    max_tokens: int = 2048


def load_task(path: str | Path) -> AgentTask:
    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AgentTask.model_validate(raw)

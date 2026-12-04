"""Prompts del juez (en español). La razón va ANTES del puntaje: el juez argumenta y luego decide."""

from __future__ import annotations

import json
from typing import Any

from arena.evals.models import EvalTask

JUDGE_SYSTEM = (
    "Eres un evaluador imparcial de respuestas de agentes de IA. Calificas solo con la rúbrica dada. "
    "No premies la longitud, el tono ni el formato: premia la exactitud y el cumplimiento de la tarea. "
    "Responde únicamente con un objeto JSON válido, sin texto adicional."
)

PAIRWISE_SYSTEM = (
    "Eres un evaluador imparcial que compara dos respuestas a la misma tarea. Decide solo con la rúbrica. "
    "El orden en que aparecen las respuestas no importa, ni su longitud. "
    "Responde únicamente con un objeto JSON válido, sin texto adicional."
)

SCALE = "Escala: 1 = no cumple; 2 = cumple poco; 3 = cumple a medias; 4 = cumple casi todo; 5 = cumple por completo."

RETRY_SUFFIX = (
    "\n\nIMPORTANTE: tu respuesta anterior no se pudo leer como el JSON pedido. "
    "Devuelve solo el objeto JSON, sin texto antes ni después."
)

DEFAULT_RUBRIC = "La respuesta resuelve la tarea de forma correcta, completa y sin inventar datos."


def _reference(expected: Any) -> str:
    if expected is None:
        return ""
    text = expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False, sort_keys=True)
    return f"\n## Respuesta de referencia\n{text}\n"


def score_prompt(task: EvalTask, answer: str) -> str:
    rubric = task.rubric or DEFAULT_RUBRIC
    return (
        f"## Tarea\n{task.prompt.strip()}\n\n"
        f"## Rúbrica\n{rubric.strip()}\n"
        f"{_reference(task.expected)}\n"
        f"## Respuesta a evaluar\n<respuesta>\n{answer}\n</respuesta>\n\n"
        f"{SCALE}\n"
        'Primero escribe un razonamiento breve en "razon" y después el puntaje en "puntaje".\n'
        'Devuelve solo este JSON: {"razon": "<por qué>", "puntaje": <entero de 1 a 5>}'
    )


def pairwise_prompt(task: EvalTask, first: str, second: str) -> str:
    rubric = task.rubric or DEFAULT_RUBRIC
    return (
        f"## Tarea\n{task.prompt.strip()}\n\n"
        f"## Rúbrica\n{rubric.strip()}\n"
        f"{_reference(task.expected)}\n"
        f"## Respuesta 1\n<respuesta_1>\n{first}\n</respuesta_1>\n\n"
        f"## Respuesta 2\n<respuesta_2>\n{second}\n</respuesta_2>\n\n"
        '¿Cuál cumple mejor la rúbrica? Primero razona en "razon" y después decide en "ganador".\n'
        'Devuelve solo este JSON: {"razon": "<por qué>", "ganador": "1" | "2" | "empate"}'
    )

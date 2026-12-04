"""Reflector: lee una corrida fallida de ``dev`` y propone de 1 a 3 reglas cortas.

Inspirado en ACE (Agentic Context Engineering, arxiv 2510.04618); no es una reproducción.
Las reglas salen con estado ``proposed``: ninguna entra al prompt sin aprobación humana.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any, cast

from arena.evals.models import EvalTask
from arena.learn.feedback import now_iso
from arena.learn.models import MAX_RULE_CHARS, FeedbackMark, Rule
from arena.providers.base import GenerateRequest, Provider, UserMessage
from arena.providers.fake import ScriptedProvider, ScriptedTurn
from arena.trace.schema import RunTrace

MAX_RULES_PER_MARK = 3
SYNTHETIC_REFLECTOR_MODEL = "reflector-sintetico"
SYNTHETIC_PREFIX = "[sintética]"

REFLECTOR_SYSTEM = (
    "Eres el Reflector de un bucle de aprendizaje de contexto para agentes. "
    "Analizas UNA corrida fallida y propones de 1 a 3 reglas cortas que habrían evitado el fallo.\n"
    "Cada regla:\n"
    f"- una sola idea, en imperativo, máximo {MAX_RULE_CHARS} caracteres;\n"
    "- general: sin nombres, fechas, ids ni respuestas propias de esta tarea;\n"
    "- distinta de las reglas existentes (no las repitas ni las contradigas).\n"
    'Responde SOLO con JSON, sin texto extra: {"reglas": [{"texto": "..."}]}. '
    'Si no hay una regla útil, responde {"reglas": []}.'
)

_TEXT_KEYS = ("texto", "text", "regla", "rule")
_LIST_KEYS = ("reglas", "rules")


def rule_id(text: str) -> str:
    """Id determinista: ``R`` + 8 hex del sha256 del texto normalizado (minúsculas, espacios simples)."""
    norm = " ".join(text.lower().split())
    return "R" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8]


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_run(run: RunTrace, *, max_chars: int = 3000) -> str:
    """Resumen legible de la traza: estado, error, tool calls con resultado y texto final."""
    lines = [f"estado: {run.status}"]
    if run.error:
        lines.append(f"error: {_clip(run.error, 300)}")
    for step in run.steps:
        if step.error:
            lines.append(f"paso {step.step}: error {_clip(step.error, 200)}")
        for call in step.tool_calls:
            args = json.dumps(call.tool_args, ensure_ascii=False, sort_keys=True)
            outcome = "ERROR " if call.is_error else ""
            if call.parse_error:
                outcome += f"(argumentos inválidos: {call.parse_error}) "
            lines.append(
                f"paso {step.step}: {call.tool_name}({_clip(args, 200)}) -> {outcome}{_clip(call.tool_result, 200)}"
            )
    lines.append(f"texto final: {_clip(run.final_text, 1200) or '(vacío)'}")
    return _clip("\n".join(lines), max_chars)


def _expected_text(mark: FeedbackMark, task: EvalTask) -> str | None:
    if mark.expected:
        return mark.expected
    if task.expected is None:
        return None
    if isinstance(task.expected, str):
        return task.expected
    return json.dumps(task.expected, ensure_ascii=False, sort_keys=True, default=str)


def build_prompt(mark: FeedbackMark, run: RunTrace, task: EvalTask, existing: Sequence[Rule]) -> str:
    """Mensaje de usuario del Reflector (en español)."""
    parts = [
        f"Tarea {task.id} (suite {task.suite}).",
        f"Instrucciones del sistema:\n{_clip(task.system, 800)}",
        f"Pedido:\n{_clip(task.prompt, 800)}",
        f"Corrida fallida ({run.model_id}):\n{summarize_run(run)}",
        f"Por qué falló: {mark.note or '(sin nota)'}",
    ]
    expected = _expected_text(mark, task)
    if expected:
        parts.append(f"Respuesta o resultado esperado:\n{_clip(expected, 600)}")
    active = [r for r in existing if r.status in ("proposed", "approved")]
    if active:
        parts.append("Reglas existentes (no las repitas):\n" + "\n".join(f"- {r.text}" for r in active))
    else:
        parts.append("Reglas existentes: ninguna.")
    parts.append('Devuelve solo el JSON {"reglas": [{"texto": "..."}]}.')
    return "\n\n".join(parts)


def _json_candidates(raw: str) -> list[str]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    out = [fenced.group(1).strip()] if fenced else []
    out.append(text)
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            out.append(text[start : end + 1])
    return out


def _items(value: Any) -> list[Any] | None:
    if isinstance(value, list):
        return cast(list[Any], value)
    if isinstance(value, dict):
        data = cast(dict[str, Any], value)
        for key in _LIST_KEYS:
            if isinstance(data.get(key), list):
                return cast(list[Any], data[key])
    return None


def _item_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        data = cast(dict[str, Any], item)
        for key in _TEXT_KEYS:
            if isinstance(data.get(key), str):
                return cast(str, data[key])
    return ""


def parse_rules(raw: str) -> list[str]:
    """Extrae los textos de regla de la salida del modelo. Nunca lanza: si no hay JSON útil, ``[]``.

    Acepta bloques ```json, texto alrededor del JSON, la clave ``reglas`` o ``rules`` y
    elementos como objeto (``texto``) o string. Descarta vacías y las de más de
    ``MAX_RULE_CHARS`` caracteres (no se recortan: una regla cortada cambia de sentido).
    """
    for candidate in _json_candidates(raw):
        try:
            value: Any = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        items = _items(value)
        if items is None:
            continue
        texts: list[str] = []
        for item in items:
            text = " ".join(_item_text(item).split())
            if text and len(text) <= MAX_RULE_CHARS:
                texts.append(text)
        return texts
    return []


class Reflector:
    """Propone reglas a partir de una marca ``bad`` sobre una corrida de ``dev``."""

    def __init__(
        self,
        provider: Provider,
        model: str,
        *,
        max_rules: int = MAX_RULES_PER_MARK,
        clock: Callable[[], str] = now_iso,
    ) -> None:
        self.provider = provider
        self.model = model
        self.max_rules = max_rules
        self._clock = clock
        self.last_raw: str = ""

    @property
    def source(self) -> str:
        return self.provider.source_for(self.model)

    async def propose(
        self,
        mark: FeedbackMark,
        run: RunTrace,
        task: EvalTask,
        existing: Sequence[Rule],
    ) -> list[Rule]:
        if task.split != "dev":
            raise ValueError(f"el Reflector solo ve tareas dev; {task.id} es {task.split}")
        if mark.task_id != task.id or mark.run_id != run.run_id:
            raise ValueError("la marca, la corrida y la tarea no coinciden")
        request = GenerateRequest(
            model=self.model,
            system=REFLECTOR_SYSTEM,
            messages=(UserMessage(build_prompt(mark, run, task, existing)),),
            max_tokens=1024,
        )
        response = await self.provider.generate(request)
        self.last_raw = response.assistant.text
        stamp = self._clock()
        rules: list[Rule] = []
        seen: set[str] = set()
        for text in parse_rules(response.assistant.text):
            rid = rule_id(text)
            if rid in seen:
                continue
            seen.add(rid)
            rules.append(
                Rule(
                    id=rid,
                    text=text,
                    evidence=[run.run_id],
                    proposed_by=self.model,
                    proposed_source=self.source,
                    created_at=stamp,
                )
            )
            if len(rules) >= self.max_rules:
                break
        return rules


def synthetic_rule_text(mark: FeedbackMark) -> str:
    """Regla sintética (modo fake), marcada como tal para que nadie la confunda con una real."""
    note = _clip(mark.note.split(";")[0], 120) if mark.note else "el fallo"
    return _clip(f"{SYNTHETIC_PREFIX} Antes de responder, revisa lo que causó: {note}", MAX_RULE_CHARS)


def synthetic_reflector_provider(marks: Sequence[FeedbackMark]) -> ScriptedProvider:
    """Proveedor guionado con una respuesta JSON por marca. Sin red ni costo; salida ``synthetic``."""
    turns = [
        ScriptedTurn(text=json.dumps({"reglas": [{"texto": synthetic_rule_text(m)}]}, ensure_ascii=False))
        for m in marks
    ]
    return ScriptedProvider(turns, name="fake")

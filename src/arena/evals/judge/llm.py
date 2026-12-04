"""Juez LLM: puntaje 1-5 con rúbrica y comparación por pares en los dos órdenes.

Las llamadas pasan por el mismo ``Provider`` que los candidatos, así que
``RecordingProvider`` y ``ReplayProvider`` graban y reproducen también al juez.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable
from typing import Any, Literal, cast

from arena.evals.judge.prompts import (
    JUDGE_SYSTEM,
    PAIRWISE_SYSTEM,
    RETRY_SUFFIX,
    pairwise_prompt,
    score_prompt,
)
from arena.evals.models import EvalTask, JudgeVerdict, PairWinner, PairwiseVerdict
from arena.providers.base import GenerateRequest, Provider, ProviderError, UserMessage
from arena.providers.pricing import PriceTable

Position = Literal["1", "2", "tie"]

# Ganador posicional -> etiqueta original, según qué respuesta se mostró primero.
_AB: dict[Position, PairWinner] = {"1": "a", "2": "b", "tie": "tie"}
_BA: dict[Position, PairWinner] = {"1": "b", "2": "a", "tie": "tie"}

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SCORE_RE = re.compile(r"\"?(?:puntaje|score)\"?\s*[:=]\s*\"?([1-5])(?![\d.])")
_REASON_RE = re.compile(r"\"?(?:razon|razón|reason)\"?\s*[:=]\s*\"(.*?)\"\s*[,}]", re.DOTALL)
_WINNER_RE = re.compile(r"\"?ganador\"?\s*[:=]\s*\"?(1|2|empate|a|b|tie)\b", re.IGNORECASE)


def json_objects(text: str) -> list[dict[str, Any]]:
    """Objetos JSON encontrados en ``text``: dentro de bloques ```json``` o incrustados en prosa."""
    chunks = [m.group(1) for m in _FENCE.finditer(text)]
    chunks.append(text)
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    for chunk in chunks:
        for i, ch in enumerate(chunk):
            if ch != "{":
                continue
            try:
                value, _ = decoder.raw_decode(chunk, i)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                found.append(cast(dict[str, Any], value))
    return found


def _as_score(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and value.is_integer():
        n = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
    else:
        return None
    return n if 1 <= n <= 5 else None


def parse_score(text: str) -> tuple[int, str] | None:
    """``(puntaje 1-5, razón)`` o ``None`` si la salida no trae un puntaje válido."""
    for obj in json_objects(text):
        raw = obj.get("puntaje", obj.get("score"))
        n = _as_score(raw)
        if n is not None:
            reason = obj.get("razon", obj.get("razón", obj.get("reason", "")))
            return n, str(reason)
    # JSON roto (comillas sin escapar, etc.): último recurso con regex.
    match = _SCORE_RE.search(text)
    if match is None:
        return None
    reason_match = _REASON_RE.search(text)
    return int(match.group(1)), reason_match.group(1) if reason_match else ""


def _as_position(value: Any) -> Position | None:
    token = str(value).strip().lower()
    if token in ("1", "a", "respuesta 1"):
        return "1"
    if token in ("2", "b", "respuesta 2"):
        return "2"
    if token in ("empate", "tie", "0"):
        return "tie"
    return None


def parse_winner(text: str) -> Position | None:
    """Ganador posicional (``"1"``, ``"2"`` o ``"tie"``) o ``None`` si no se puede leer."""
    for obj in json_objects(text):
        if "ganador" in obj or "winner" in obj:
            pos = _as_position(obj.get("ganador", obj.get("winner")))
            if pos is not None:
                return pos
    match = _WINNER_RE.search(text)
    return _as_position(match.group(1)) if match else None


def stable_int(text: str) -> int:
    """Entero estable entre procesos (``hash()`` de Python cambia con PYTHONHASHSEED)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


class LLMJudge:
    """Juez LLM sobre un ``Provider``. Un reintento si la salida no se puede leer."""

    def __init__(self, provider: Provider, model: str, prices: PriceTable, *, max_tokens: int = 512) -> None:
        self.provider = provider
        self.model = model
        self.prices = prices
        self.max_tokens = max_tokens

    @property
    def source(self) -> str:
        return self.provider.source_for(self.model)

    async def _ask[T](
        self, system: str, prompt: str, parse: Callable[[str], T | None]
    ) -> tuple[T | None, float | None, str | None]:
        """Pregunta hasta 2 veces. Devuelve (resultado, costo total, error)."""
        total = 0.0
        known = True
        error: str | None = None
        for attempt in range(2):
            text = prompt if attempt == 0 else prompt + RETRY_SUFFIX
            request = GenerateRequest(
                model=self.model, system=system, messages=(UserMessage(text),), max_tokens=self.max_tokens
            )
            try:
                response = await self.provider.generate(request)
            except ProviderError as exc:
                return None, (total if known else None), f"error del proveedor del juez: {exc}"
            cost = self.prices.cost(self.model, response.usage) if response.usage.reported else None
            if cost is None:
                known = False
            else:
                total += cost.usd
            parsed = parse(response.assistant.text)
            if parsed is not None:
                return parsed, (round(total, 10) if known else None), None
            error = "salida del juez no se pudo leer como JSON tras 1 reintento"
        return None, (round(total, 10) if known else None), error

    async def score_detail(self, task: EvalTask, answer: str) -> tuple[JudgeVerdict | None, str | None]:
        """Como ``score`` pero con el motivo cuando no hay veredicto."""
        parsed, cost, error = await self._ask(JUDGE_SYSTEM, score_prompt(task, answer), parse_score)
        if parsed is None:
            return None, error
        raw, reason = parsed
        verdict = JudgeVerdict(
            judge_model=self.model,
            judge_source=self.source,
            raw_score=raw,
            score=(raw - 1) / 4,
            reason=reason,
            cost_usd=cost,
        )
        return verdict, None

    async def score(self, task: EvalTask, answer: str) -> JudgeVerdict | None:
        """Puntaje 1-5 con la rúbrica de ``task``; ``score = (raw - 1) / 4``. ``None`` si no se pudo leer."""
        verdict, _ = await self.score_detail(task, answer)
        return verdict

    async def _winner(self, task: EvalTask, first: str, second: str) -> Position:
        pos, _, _ = await self._ask(PAIRWISE_SYSTEM, pairwise_prompt(task, first, second), parse_winner)
        return pos or "tie"  # ilegible = sin preferencia

    async def compare(
        self,
        task: EvalTask,
        answer_a: str,
        answer_b: str,
        *,
        model_a: str,
        model_b: str,
        seed: int,
    ) -> PairwiseVerdict:
        """Compara en orden A/B y B/A. Si el veredicto cambia con el orden, el final es empate."""
        rng = random.Random(seed + stable_int(task.id))
        first_order: Literal["ab", "ba"] = "ab" if rng.random() < 0.5 else "ba"

        async def run_ab() -> PairWinner:
            pos = await self._winner(task, answer_a, answer_b)
            return _AB[pos]

        async def run_ba() -> PairWinner:
            pos = await self._winner(task, answer_b, answer_a)
            return _BA[pos]

        if first_order == "ab":
            winner_ab = await run_ab()
            winner_ba = await run_ba()
        else:
            winner_ba = await run_ba()
            winner_ab = await run_ab()
        inconsistent = winner_ab != winner_ba
        return PairwiseVerdict(
            task_id=task.id,
            model_a=model_a,
            model_b=model_b,
            judge_model=self.model,
            seed=seed,
            first_order=first_order,
            winner_ab=winner_ab,
            winner_ba=winner_ba,
            final="tie" if inconsistent else winner_ab,
            inconsistent=inconsistent,
        )

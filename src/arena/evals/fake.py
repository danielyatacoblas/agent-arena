"""Proveedores sintéticos para tests, demo y UI. NO son mediciones de ningún modelo.

Sus respuestas salen de un hash (modelo + prompt + semilla), no de un LLM. Todo lo
que producen lleva ``source="synthetic"`` y así queda en trazas, reportes y cassettes.
Los tokens también son sintéticos (largo del texto / 4); si el modelo está en la tabla
de precios, el costo calculado sobre esos tokens es ilustrativo, nunca un gasto real.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from arena.providers.base import (
    AssistantMessage,
    Clock,
    GenerateRequest,
    ProviderResponse,
    Usage,
    UserMessage,
    now,
)

SYNTHETIC_SOURCE = "synthetic"


def _digest(*parts: object) -> int:
    data = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(data).hexdigest()[:16], 16)


def _unit(value: int) -> float:
    return (value % 1_000_000) / 1_000_000


def _last_user_text(request: GenerateRequest) -> str:
    for message in reversed(request.messages):
        if isinstance(message, UserMessage):
            return message.text
    return ""


def _response(request: GenerateRequest, text: str, h: int, clock: Clock, report_usage: bool) -> ProviderResponse:
    latency = 0.2 + (h % 800) / 1000
    t_start = clock()
    prompt_chars = len(request.system) + sum(len(m.text) for m in request.messages if isinstance(m, UserMessage))
    usage = Usage(
        tokens_in=max(1, prompt_chars // 4),
        tokens_out=max(1, len(text) // 4),
        reported=report_usage,
    )
    return ProviderResponse(
        assistant=AssistantMessage(text=text, provider=None),
        usage=usage,
        finish_reason="stop",
        raw_finish_reason="stop",
        t_start=t_start,
        t_first_token=t_start + latency * 0.3,
        t_end=t_start + latency,
        source=SYNTHETIC_SOURCE,
    )


class SyntheticCandidate:
    """Candidato sintético determinista por (modelo, prompt, semilla). Nunca llama tools.

    - Con probabilidad ``quality`` responde "bien": si el prompt pide JSON y encuentra el
      ``expected`` de la tarea (``expected_by_prompt``: prompt -> valor esperado), devuelve
      ese JSON; si no pide JSON, una respuesta corta en español (con el esperado si es texto).
    - Si no, una respuesta plausible pero rota (JSON incompleto o con datos equivocados).
    """

    def __init__(
        self,
        name: str = "synthetic",
        quality: float = 0.7,
        seed: int = 0,
        *,
        expected_by_prompt: Mapping[str, Any] | None = None,
        clock: Clock = now,
        report_usage: bool = True,
    ) -> None:
        self.name = name
        self.quality = quality
        self.seed = seed
        # Claves más largas primero: con RAG el prompt trae contexto alrededor del original.
        self._expected = sorted((expected_by_prompt or {}).items(), key=lambda kv: -len(kv[0]))
        self._clock = clock
        self._report_usage = report_usage
        self.requests: list[GenerateRequest] = []

    def source_for(self, model: str) -> str:
        return SYNTHETIC_SOURCE

    def _find_expected(self, prompt: str) -> tuple[bool, Any]:
        for key, value in self._expected:
            if key and (key == prompt or key.strip() in prompt):
                return True, value
        return False, None

    def answer(self, model: str, prompt: str) -> str:
        h = _digest("cand", self.seed, model, prompt)
        good = _unit(h) < self.quality
        found, expected = self._find_expected(prompt)
        if "json" in prompt.lower():
            if good and found:
                return json.dumps(expected, ensure_ascii=False)
            if (h >> 20) % 2 == 0:
                return '{"resultado": "pendiente", "datos": ['  # JSON cortado
            return json.dumps({"resultado": None, "nota": "no encontré los datos pedidos"}, ensure_ascii=False)
        if good:
            if found and isinstance(expected, str):
                return f"{expected}"
            return "Revisé la solicitud y esta es mi respuesta breve: se puede hacer siguiendo los pasos indicados."
        return "No tengo información suficiente para responder con certeza."

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        self.requests.append(request)
        prompt = _last_user_text(request)
        text = self.answer(request.model, prompt)
        return _response(
            request, text, _digest("lat", self.seed, request.model, prompt), self._clock, self._report_usage
        )


class SyntheticJudge:
    """Juez sintético: devuelve ``{"razon": ..., "puntaje": n}`` (o ``"ganador"`` en pares) por hash.

    Sirve para probar el flujo del juez sin gastar. Sus puntajes no miden nada.
    """

    def __init__(
        self,
        name: str = "synthetic-judge",
        seed: int = 0,
        *,
        clock: Clock = now,
        report_usage: bool = True,
    ) -> None:
        self.name = name
        self.seed = seed
        self._clock = clock
        self._report_usage = report_usage
        self.requests: list[GenerateRequest] = []

    def source_for(self, model: str) -> str:
        return SYNTHETIC_SOURCE

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        self.requests.append(request)
        prompt = _last_user_text(request)
        h = _digest("judge", self.seed, request.model, prompt)
        if '"ganador"' in prompt:
            winner = ("1", "2", "empate")[h % 3]
            payload: dict[str, Any] = {"razon": "Veredicto sintético (fixture, no es una medición).", "ganador": winner}
        else:
            payload = {"razon": "Puntaje sintético (fixture, no es una medición).", "puntaje": 1 + h % 5}
        text = json.dumps(payload, ensure_ascii=False)
        return _response(request, text, h, self._clock, self._report_usage)

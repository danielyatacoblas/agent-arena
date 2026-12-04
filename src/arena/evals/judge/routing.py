"""Elección del juez: nunca de la misma familia que el candidato (evita autopreferencia)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from arena.providers.pricing import OLLAMA_PREFIX, PriceTable

# Jueces por defecto en modo live (baratos y de otra familia).
CLAUDE_JUDGE = "claude-haiku-5-5"
GEMINI_JUDGE = "gemini-3.5-flash-lite"

_FAMILY = re.compile(r"[a-z]+")

# Familia de ARQUITECTURA base, no la marca: deepseek-r1:8b es un destilado sobre Qwen3
# (Ollama /api/show: details.family "qwen3", basename "DeepSeek-R1-0528-Qwen3").
# Claves: nombre del modelo en Ollama, sin "ollama/" ni la variante "?...".
KNOWN_BASE_FAMILIES: dict[str, str] = {"deepseek-r1:8b": "qwen"}


def base_model(model: str) -> str:
    """Modelo sin la variante: ``ollama/qwen3:4b?temperature=0.7&label=ace`` -> ``ollama/qwen3:4b``."""
    return model.strip().split("?", 1)[0]


def _letters(name: str) -> str:
    match = _FAMILY.match(name.strip().lower())
    return match.group(0) if match else name.strip().lower()


def family(model: str, families: Mapping[str, str] | None = None) -> str:
    """Familia de arquitectura base del modelo.

    Orden: ``families`` (override, p. ej. leído de la metadata de Ollama; se acepta la clave
    con o sin ``ollama/``), luego ``KNOWN_BASE_FAMILIES``, luego la heurística: letras antes
    del primer dígito, ``:`` o ``-``. Los valores se normalizan igual (``qwen3`` -> ``qwen``).

    ``claude-haiku-5-5`` -> ``claude``; ``ollama/qwen3:4b`` -> ``qwen``;
    ``ollama/deepseek-r1:8b`` -> ``qwen``; ``ollama/llama3.2:3b`` -> ``llama``.
    """
    full = base_model(model)
    name = full.lower()
    if name.startswith(OLLAMA_PREFIX):
        name = name[len(OLLAMA_PREFIX) :]
    if families:
        for key in (model.strip(), full, name):
            if key in families:
                return _letters(families[key])
    if name in KNOWN_BASE_FAMILIES:
        return _letters(KNOWN_BASE_FAMILIES[name])
    return _letters(name)


def _provider(model: str, prices: PriceTable) -> str | None:
    try:
        return prices.provider_for(model)
    except KeyError:
        return None


def _preferred(candidate: str, prices: PriceTable, families: Mapping[str, str] | None) -> str | None:
    provider = _provider(candidate, prices)
    fam = family(candidate, families)
    if provider == "claude" or (provider is None and fam == "claude"):
        return GEMINI_JUDGE
    if provider in ("gemini", "deepseek-vertex") or (provider is None and fam in ("gemini", "deepseek")):
        return CLAUDE_JUDGE
    return None


def judge_for(
    candidate: str,
    available_judges: Sequence[str],
    prices: PriceTable,
    families: Mapping[str, str] | None = None,
) -> str:
    """Juez para ``candidate``.

    - Claude -> ``gemini-3.5-flash-lite``; Gemini o DeepSeek (Vertex) -> ``claude-haiku-5-5``,
      si están en ``available_judges`` o si la lista está vacía (defaults de live).
    - Si no, el primer juez disponible de otra familia (siempre el caso de ``ollama/<m>``).
    - ``ValueError`` si no hay ninguno de otra familia.

    La familia es la de arquitectura base (ver ``family``); ``families`` la sobrescribe.
    """
    cand_family = family(candidate)
    available = [j.strip() for j in available_judges if j.strip()]
    preferred = _preferred(candidate, prices, families)
    if preferred is not None and family(preferred) != cand_family and (not available or preferred in available):
        return preferred
    for judge in available:
        if family(judge, families) != cand_family:
            return judge
    raise ValueError(
        f"no hay juez de otra familia para {candidate} (familia {cand_family}); "
        f"disponibles: {', '.join(available) or 'ninguno'}. Usa --judges con un modelo de otra familia."
    )

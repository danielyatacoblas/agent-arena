"""Crea el adaptador correcto para un modelo según el modo de corrida.

Modos:
- ``live``: APIs pagas (Claude, Gemini, DeepSeek MaaS). Requiere OK explícito de gasto.
- ``ollama``: modelos locales ``ollama/<modelo>``. Gratis.
- ``replay``: cassette grabado. Sin red.
- ``fake``: proveedor guionado; lo arma quien llama (tests, demo sintética).
"""

from __future__ import annotations

import os
from typing import Literal

from arena.providers.base import Provider
from arena.providers.pricing import PriceTable

Mode = Literal["live", "ollama", "replay", "fake"]
PROJECT_ENVS = ("ARENA_GCP_PROJECT", "GOOGLE_CLOUD_PROJECT")
PAID_PROVIDERS = ("claude", "gemini", "deepseek-vertex")


def gcp_project() -> str:
    for env in PROJECT_ENVS:
        value = os.environ.get(env)
        if value:
            return value
    raise RuntimeError("Falta el proyecto de Google Cloud: define ARENA_GCP_PROJECT o GOOGLE_CLOUD_PROJECT.")


def build_provider(provider: str) -> Provider:
    """Adaptador real. Los SDK se importan aquí para no exigir credenciales en tests."""
    if provider == "claude":
        from arena.providers.claude import ClaudeProvider

        return ClaudeProvider()
    if provider == "gemini":
        from arena.providers.gemini import GeminiProvider

        return GeminiProvider(project=gcp_project(), location=os.environ.get("ARENA_GEMINI_LOCATION", "global"))
    if provider == "deepseek-vertex":
        from arena.providers.deepseek_vertex import DeepSeekVertexProvider

        return DeepSeekVertexProvider(
            project=gcp_project(), location=os.environ.get("ARENA_DEEPSEEK_LOCATION", "global")
        )
    if provider == "ollama":
        from arena.providers.ollama import OllamaProvider

        return OllamaProvider()
    raise ValueError(f"proveedor no soportado: {provider}")


def provider_for_model(model: str, prices: PriceTable) -> Provider:
    return build_provider(prices.provider_for(model))


def make_candidate(
    model: str,
    mode: Mode,
    prices: PriceTable,
    *,
    cassette_path: str | None = None,
    allow_spend: bool = False,
) -> Provider:
    """Proveedor para ``model`` en ``mode``. Nunca crea un proveedor pago sin ``allow_spend``."""
    provider = prices.provider_for(model)
    if mode == "replay":
        if cassette_path is None:
            raise ValueError("el modo replay necesita un cassette")
        from arena.providers.replay import Cassette, ReplayProvider

        return ReplayProvider(Cassette.load(cassette_path), provider)
    if mode == "ollama":
        if provider != "ollama":
            raise ValueError(f"modo ollama solo acepta modelos ollama/<modelo>; recibido {model}")
        return build_provider("ollama")
    if mode == "live":
        if provider in PAID_PROVIDERS and not allow_spend:
            raise PermissionError(f"{model} es pago: requiere OK explícito de gasto (--yes)")
        return build_provider(provider)
    raise ValueError("el modo fake no usa el registro: pasa un ScriptedProvider")

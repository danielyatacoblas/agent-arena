"""Construir adaptadores no hace llamadas: solo valida configuración."""

from __future__ import annotations

import pytest

from arena.providers.claude import ClaudeProvider
from arena.providers.deepseek_vertex import DeepSeekVertexProvider
from arena.providers.pricing import PriceTable
from arena.providers.registry import build_provider, gcp_project, provider_for_model


def test_gcp_project_required() -> None:
    with pytest.raises(RuntimeError, match="ARENA_GCP_PROJECT"):
        gcp_project()


def test_gcp_project_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "p-fallback")
    assert gcp_project() == "p-fallback"
    monkeypatch.setenv("ARENA_GCP_PROJECT", "p-arena")
    assert gcp_project() == "p-arena"


def test_build_known_providers(monkeypatch: pytest.MonkeyPatch, prices: PriceTable) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "clave-de-test")
    monkeypatch.setenv("ARENA_GCP_PROJECT", "p")
    assert isinstance(provider_for_model("claude-haiku-5-5", prices), ClaudeProvider)
    assert isinstance(provider_for_model("deepseek-v4.1-flash-maas", prices), DeepSeekVertexProvider)


def test_unknown_provider() -> None:
    with pytest.raises(ValueError, match="no soportado"):
        build_provider("deepseek-api")

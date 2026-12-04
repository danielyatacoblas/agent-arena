"""Grabar y reproducir: la misma corrida sale igual sin red, con los tiempos grabados."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena.agent.loop import run_agent
from arena.agent.tasks import load_task
from arena.providers.base import GenerateRequest, ProviderError, UserMessage
from arena.providers.fake import ScriptedProvider, reservas_demo_script
from arena.providers.pricing import PriceTable
from arena.providers.registry import make_candidate
from arena.providers.replay import Cassette, RecordingProvider, ReplayProvider

TASK = load_task(Path(__file__).resolve().parents[1] / "datasets" / "smoke" / "reservas-001.yaml")


def comparable(run_json: dict[str, object]) -> dict[str, object]:
    """Quita lo que depende del reloj y del id de corrida."""
    drop = {"run_id", "started_at", "ended_at", "latency_ms", "replayed"}
    out = {k: v for k, v in run_json.items() if k not in drop}
    steps = []
    for step in run_json["steps"]:  # type: ignore[union-attr]
        steps.append(
            {k: v for k, v in step.items() if k not in {"run_id", "t_start", "t_first_token", "t_end", "replayed"}}
        )  # type: ignore[union-attr]
    out["steps"] = steps
    return out


async def test_record_then_replay_is_identical(tmp_path: Path, prices: PriceTable) -> None:
    cassette = Cassette()
    recorder = RecordingProvider(ScriptedProvider(reservas_demo_script()), cassette)
    original = await run_agent(recorder, "claude-haiku-5-5", TASK, prices)
    path = tmp_path / "c.json"
    cassette.save(path)

    replay = ReplayProvider(Cassette.load(path), "fake")
    again = await run_agent(replay, "claude-haiku-5-5", TASK, prices)

    assert comparable(again.model_dump(mode="json")) == comparable(original.model_dump(mode="json"))
    assert again.source == "synthetic"  # el replay conserva el origen de la grabación
    assert again.replayed
    assert not original.replayed
    assert [s.ttft_ms for s in again.steps] == [s.ttft_ms for s in original.steps]
    assert [s.latency_ms for s in again.steps] == [s.latency_ms for s in original.steps]
    text = path.read_text(encoding="utf-8").lower()
    assert "authorization" not in text
    assert "api_key" not in text


async def test_unrecorded_request_fails_clearly() -> None:
    replay = ReplayProvider(Cassette(), "claude")
    with pytest.raises(ProviderError, match="no grabada"):
        await replay.generate(GenerateRequest(model="m", system="", messages=(UserMessage("x"),)))


def test_registry_modes(tmp_path: Path, prices: PriceTable) -> None:
    cassette = tmp_path / "c.json"
    Cassette().save(cassette)
    assert isinstance(make_candidate("claude-haiku-5-5", "replay", prices, cassette_path=str(cassette)), ReplayProvider)
    with pytest.raises(PermissionError):
        make_candidate("claude-haiku-5-5", "live", prices)
    with pytest.raises(ValueError, match="ollama"):
        make_candidate("claude-haiku-5-5", "ollama", prices)
    with pytest.raises(ValueError, match="cassette"):
        make_candidate("claude-haiku-5-5", "replay", prices)
    from arena.providers.ollama import OllamaProvider

    assert isinstance(make_candidate("ollama/qwen3:4b", "ollama", prices), OllamaProvider)
    assert isinstance(make_candidate("ollama/qwen3:4b", "live", prices), OllamaProvider)  # gratis: sin --yes

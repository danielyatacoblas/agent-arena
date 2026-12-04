"""Límites duros de la UI web: cada regla con reloj y entorno inyectados."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from arena.agent.tasks import AgentTask
from arena.web.limits import LimitError, Limits, LimitsConfig, SpendLedger

DAY = dt.datetime(2026, 12, 3, 12, tzinfo=dt.UTC).timestamp()


class Clock:
    def __init__(self, t: float = DAY) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make(tmp_path: Path, env: dict[str, str] | None = None, clock: Clock | None = None, **cfg: float) -> Limits:
    c = clock or Clock()
    config = LimitsConfig(**cfg)  # type: ignore[arg-type]
    return Limits(config, SpendLedger(tmp_path / "spend.json", clock=c), clock=c, environ=env or {})


def test_config_from_env() -> None:
    cfg = LimitsConfig.from_env({"ARENA_DAILY_CAP_USD": "0.5", "ARENA_MONTHLY_CAP_USD": "x"})
    assert cfg.daily_cap_usd == 0.5
    assert cfg.monthly_cap_usd == 5.0  # valor inválido: se usa el defecto
    assert LimitsConfig.from_env({}).daily_cap_usd == 0.25


def test_ledger_persists_per_day(tmp_path: Path) -> None:
    clock = Clock()
    ledger = SpendLedger(tmp_path / "spend.json", clock=clock)
    ledger.add(0.1)
    ledger.add(0.05)
    assert ledger.spent_today() == pytest.approx(0.15)
    clock.t += 86400
    assert ledger.spent_today() == 0.0
    assert ledger.spent_month() == pytest.approx(0.15)
    data = json.loads((tmp_path / "spend.json").read_text(encoding="utf-8"))
    assert data["days"]["2026-12-03"] == pytest.approx(0.15)
    # Otro proceso lee el mismo archivo.
    assert SpendLedger(tmp_path / "spend.json", clock=Clock()).spent_today() == pytest.approx(0.15)


def test_corrupt_ledger_blocks_live(tmp_path: Path) -> None:
    (tmp_path / "spend.json").write_text("{no es json", encoding="utf-8")
    lim = make(tmp_path, {"ARENA_MODE": "live"})
    assert lim.resolve_mode("live", has_cassette=True).mode == "replay"


def test_daily_cap_falls_back_to_replay(tmp_path: Path) -> None:
    lim = make(tmp_path, {"ARENA_MODE": "live"})
    assert lim.resolve_mode("live", has_cassette=True).mode == "live"
    lim.record_spend(0.25)
    decision = lim.resolve_mode("live", has_cassette=True)
    assert decision.mode == "replay"
    assert decision.note is not None
    assert "tope diario" in decision.note
    assert lim.resolve_mode("live", has_cassette=False).mode == "fake"


def test_monthly_cap_falls_back(tmp_path: Path) -> None:
    lim = make(tmp_path, {"ARENA_MODE": "live"}, daily_cap_usd=100.0, monthly_cap_usd=1.0)
    lim.record_spend(1.0)
    assert lim.resolve_mode("live", has_cassette=True).mode == "replay"


def test_live_is_off_without_env(tmp_path: Path) -> None:
    decision = make(tmp_path).resolve_mode("live", has_cassette=False)
    assert decision.mode == "fake"
    assert decision.note is not None
    assert "ARENA_MODE=live" in decision.note


def test_kill_switch_forces_replay(tmp_path: Path) -> None:
    env = {"ARENA_MODE": "live", "ARENA_KILL": "1"}
    lim = make(tmp_path, env)
    for requested in ("live", "ollama", "fake"):
        assert lim.resolve_mode(requested, has_cassette=True).mode == "replay"  # type: ignore[arg-type]
    env["ARENA_KILL"] = "0"  # se lee en cada pedido
    assert lim.resolve_mode("live", has_cassette=True).mode == "live"


def test_replay_without_cassette_is_synthetic(tmp_path: Path) -> None:
    assert make(tmp_path).resolve_mode("replay", has_cassette=False).mode == "fake"


def test_only_cheap_models_in_live(tmp_path: Path) -> None:
    lim = make(tmp_path)
    lim.check_live_models(["claude-haiku-5-5", "gemini-3.5-flash-lite", "deepseek-v4.1-flash-maas", "ollama/qwen3:4b"])
    with pytest.raises(LimitError, match="claude-opus-5-5"):
        lim.check_live_models(["claude-haiku-5-5", "claude-opus-5-5"])


def test_cap_task_limits_steps_and_tokens(tmp_path: Path) -> None:
    task = AgentTask(id="t", system="s", prompt="p", max_steps=20, max_tokens=8000)
    capped = make(tmp_path).cap_task(task)
    assert (capped.max_steps, capped.max_tokens) == (6, 1024)
    assert task.max_steps == 20  # no muta el original


def test_prompt_length(tmp_path: Path) -> None:
    lim = make(tmp_path)
    lim.check_prompt("a" * 2000)
    lim.check_prompt(None)
    with pytest.raises(LimitError) as info:
        lim.check_prompt("a" * 2001)
    assert info.value.status_code == 400


def test_rate_per_ip_per_minute(tmp_path: Path) -> None:
    clock = Clock()
    lim = make(tmp_path, clock=clock, per_ip_per_minute=2)
    lim.check_rate("1.1.1.1")
    lim.check_rate("1.1.1.1")
    with pytest.raises(LimitError) as info:
        lim.check_rate("1.1.1.1")
    assert info.value.status_code == 429
    lim.check_rate("2.2.2.2")  # otra IP no se ve afectada
    clock.t += 60
    lim.check_rate("1.1.1.1")


def test_max_concurrent_runs(tmp_path: Path) -> None:
    lim = make(tmp_path)
    lim.acquire()
    lim.acquire()
    with pytest.raises(LimitError) as info:
        lim.acquire()
    assert info.value.status_code == 429
    lim.release()
    lim.acquire()
    assert lim.active_runs == 2


def test_monthly_alerts(tmp_path: Path) -> None:
    lim = make(tmp_path, daily_cap_usd=100.0, monthly_cap_usd=10.0)
    assert lim.alerts() == []
    lim.record_spend(5.0)
    assert lim.alerts() == ["50"]
    lim.record_spend(4.0)
    assert lim.alerts() == ["90", "50"]

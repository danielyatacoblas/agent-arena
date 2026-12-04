from __future__ import annotations

from pathlib import Path

import pytest

from arena.cli import main
from arena.trace.store import TraceStore

TASK = str(Path(__file__).resolve().parents[1] / "datasets" / "smoke" / "reservas-001.yaml")


def test_prices(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["prices"]) == 0
    out = capsys.readouterr().out
    assert "claude-haiku-5-5" in out
    assert "deepseek-v4.1-flash-maas" in out


def test_run_fake_writes_traces(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "runs"
    code = main(["run", "--task", TASK, "--fake", "--out", str(out_dir)])
    assert code == 0
    runs = TraceStore(out_dir).load_jsonl()
    assert len(runs) == 3
    assert {r.status for r in runs} == {"ok"}
    printed = capsys.readouterr().out
    assert "gemini-3.5-flash-lite" in printed
    assert "sin verificar" in printed


def test_live_run_requires_yes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "runs"
    assert main(["run", "--task", TASK, "--out", str(out_dir)]) == 2
    assert "llamadas pagas" in capsys.readouterr().err
    assert not out_dir.exists()


def test_unknown_model_fails_early(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "--task", TASK, "--models", "gpt-x", "--fake", "--out", str(tmp_path)])
    assert code == 2
    assert "modelo desconocido" in capsys.readouterr().err

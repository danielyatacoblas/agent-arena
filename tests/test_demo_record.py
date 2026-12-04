"""``arena demo record``: orden de pasos, honestidad y la tubería completa en modo sintético."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from arena.cli import build_parser, main
from arena.demo.record import RecordPlan, commands, run_plan


def plan(tmp_path: Path, mode: str = "fake") -> RecordPlan:
    return RecordPlan(
        work=tmp_path / "work",
        export=tmp_path / "export",
        cassette=tmp_path / "demo.json",
        mode=mode,
        limit=1,
        dev_limit=1,
    )


def test_steps_never_touch_test_split_in_reflector(tmp_path: Path) -> None:
    steps = commands(plan(tmp_path, "ollama"))
    names = [name for name, _ in steps]
    assert names[0].startswith("evaluación test")
    reflect = dict(steps)["Reflector propone reglas"]
    dev_eval = str(tmp_path / "work" / "ace-dev")
    assert reflect[reflect.index("--eval") + 1] == dev_eval  # el Reflector solo ve dev
    ace_test = dict(steps)["evaluación test con reglas propuestas"]
    assert "--include-proposed" in ace_test  # rotulado: reglas sin aprobar
    for _, argv in steps:
        assert "--yes" not in argv  # nunca habilita gasto


def test_stops_at_first_failure(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []

    def fake_main(argv: Sequence[str]) -> int:
        calls.append(argv)
        return 3 if len(calls) == 2 else 0

    logs: list[str] = []
    assert run_plan(plan(tmp_path), fake_main, log=logs.append) == 3
    assert len(calls) == 2
    assert any("Falló" in line for line in logs)


def test_from_step_skips_previous_steps(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []
    p = plan(tmp_path)
    p.from_step = 6
    logs: list[str] = []
    assert run_plan(p, lambda argv: calls.append(argv) or 0, log=logs.append) == 0
    assert list(calls[0][:2]) == ["ace", "report"]
    assert len(calls) == len(commands(p)) - 5
    assert sum("omitido" in line for line in logs) == 5


def test_from_step_out_of_range(tmp_path: Path) -> None:
    p = plan(tmp_path)
    p.from_step = 99
    assert run_plan(p, lambda _argv: 0, log=lambda _line: None) == 2


def test_stops_when_reflector_proposes_no_rules(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []

    def fake_main(argv: Sequence[str]) -> int:
        calls.append(argv)
        if list(argv[:2]) == ["ace", "reflect"]:
            (tmp_path / "work" / "playbook.yaml").write_text("version: 1\nrules: []\n", encoding="utf-8")
        return 0

    logs: list[str] = []
    assert run_plan(plan(tmp_path), fake_main, log=logs.append) == 3
    assert list(calls[-1][:2]) == ["ace", "reflect"]
    assert any("no propuso reglas" in line for line in logs)


def test_dry_run_and_parser(capsys: pytest.CaptureFixture[str]) -> None:
    build_parser()  # todos los subcomandos registran sin romper
    assert main(["demo", "record", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "ollama/deepseek-r1:8b" in out
    assert "--include-proposed" in out


def test_full_pipeline_fake(tmp_path: Path) -> None:
    p = plan(tmp_path)
    args = [
        "demo",
        "record",
        "--mode",
        "fake",
        "--limit",
        "1",
        "--dev-limit",
        "1",
        "--work",
        str(p.work),
        "--cassette",
        str(p.cassette),
        "--out",
        str(p.export),
    ]
    assert main(args) == 0
    lb = json.loads((p.export / "leaderboard.json").read_text(encoding="utf-8"))
    rows = {r["candidate_id"]: r for r in lb["rows"]}
    assert rows["claude-haiku-5-5"]["status"] == "pending_real_run"
    assert rows["claude-haiku-5-5"]["mean_score"] is None
    measured = [r for r in lb["rows"] if r["status"] == "measured"]
    assert measured
    assert all(r["source"] == "synthetic" for r in measured)
    assert rows["ollama/deepseek-r1:8b"]["family"] == "qwen"
    assert rows["ollama/deepseek-r1:8b"]["judge_family"] != "qwen"
    ace = json.loads((p.export / "ace.json").read_text(encoding="utf-8"))
    assert "sin aprobar" in ace["rules_status_note"] or "antes de la aprobación" in ace["rules_status_note"]
    agreement = json.loads((p.export / "judge_agreement.json").read_text(encoding="utf-8"))
    assert agreement["status"] == "pending_labels"
    assert (p.export / "manifest.json").exists()
    # El cassette permite verificar el leaderboard sin red.
    assert main(["verify", "--eval", str(p.work / "eval-test"), "--cassette", str(p.cassette)]) == 0

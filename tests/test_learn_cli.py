"""Flujo completo de ``arena ace`` en modo fake, sin red: marks → reflect → review → approve → report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from arena.evals.models import CheckResult, EvalTask
from arena.learn import commands
from arena.learn.models import AceReport
from arena.learn.playbook import load_playbook
from arena.providers.pricing import PriceTable
from arena.trace.store import TraceStore
from tests.test_learn_support import make_report, make_run, make_score, make_task


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arena")
    commands.register(parser.add_subparsers(dest="command", required=True))
    return parser


def _run(argv: list[str], prices: PriceTable) -> int:
    args = _parser().parse_args(argv)
    return args.func(args, prices)


@pytest.fixture
def eval_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    failed = CheckResult(name="reserva_creada", type="contains", passed=False, detail="falta R-0001")
    report = make_report(
        "e-dev",
        [
            make_score("t1", 0.2, split="dev", checks=[failed], run_id="run-t1"),
            make_score("t2", 0.9, split="dev", run_id="run-t2"),
            make_score("x1", 0.1, split="test", run_id="run-x1"),
        ],
    )
    d = tmp_path / "eval"
    d.mkdir()
    (d / "report.json").write_text(report.model_dump_json(), encoding="utf-8")
    store = TraceStore(d)
    for run_id, task_id in (("run-t1", "t1"), ("run-t2", "t2"), ("run-x1", "x1")):
        store.save(make_run(run_id, task_id))
    tasks: dict[str, EvalTask] = {"t1": make_task("t1"), "t2": make_task("t2"), "x1": make_task("x1", split="test")}
    monkeypatch.setattr(commands, "load_eval_tasks", lambda root=None: tasks)
    return d


def test_ace_cli_flow(tmp_path: Path, eval_dir: Path, prices: PriceTable, capsys: pytest.CaptureFixture[str]) -> None:
    fb, pb_path = tmp_path / "feedback.jsonl", tmp_path / "playbook.yaml"
    assert _run(["ace", "marks", "--eval", str(eval_dir), "--out", str(fb)], prices) == 0
    marks = [json.loads(line) for line in fb.read_text(encoding="utf-8").splitlines()]
    assert [m["task_id"] for m in marks] == ["t1"]

    argv = ["ace", "reflect", "--eval", str(eval_dir), "--feedback", str(fb), "--mode", "fake"]
    assert _run([*argv, "--playbook", str(pb_path)], prices) == 0
    pb = load_playbook(pb_path)
    assert len(pb.rules) == 1
    rule = pb.rules[0]
    assert rule.status == "proposed"
    assert rule.text.startswith("[sintética]")
    assert rule.evidence == ["run-t1"]
    assert pb.active_texts() == []

    capsys.readouterr()
    assert _run(["ace", "review", "--playbook", str(pb_path)], prices) == 0
    assert "[proposed]" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        _run(["ace", "approve", rule.id, "--playbook", str(pb_path)], prices)  # falta --by
    assert load_playbook(pb_path).rules[0].status == "proposed"
    assert _run(["ace", "approve", rule.id, "--by", "Daniel", "--playbook", str(pb_path)], prices) == 0
    approved = load_playbook(pb_path).rules[0]
    assert approved.status == "approved"
    assert approved.approved_by == "Daniel"
    assert _run(["ace", "reject", rule.id, "--playbook", str(pb_path)], prices) == 2  # ya no está propuesta

    before = make_report("e-antes", [make_score(f"x{i}", 0.2) for i in range(6)])
    after = make_report("e-despues", [make_score(f"x{i}", 0.9) for i in range(6)], playbook=[approved.text])
    (tmp_path / "before.json").write_text(before.model_dump_json(), encoding="utf-8")
    (tmp_path / "after.json").write_text(after.model_dump_json(), encoding="utf-8")
    out = tmp_path / "ace.json"
    report_argv = ["ace", "report", "--before", str(tmp_path / "before.json"), "--after", str(tmp_path / "after.json")]
    report_argv += ["--playbook", str(pb_path), "--model", "m1", "--out", str(out), "--update-counters"]
    capsys.readouterr()
    assert _run(report_argv, prices) == 0
    printed = capsys.readouterr().out
    assert "concluyente" in printed
    rep = AceReport.model_validate_json(out.read_text(encoding="utf-8"))
    assert [r.id for r in rep.rules_evaluated] == [rule.id]
    assert rep.reflector_source == "synthetic"
    assert rep.conclusive is True
    assert load_playbook(pb_path).rules[0].helped == 6

    assert _run(["ace", "retire", rule.id, "--playbook", str(pb_path)], prices) == 0
    assert load_playbook(pb_path).active_texts() == []


def test_reflect_skips_test_marks(
    tmp_path: Path, eval_dir: Path, prices: PriceTable, capsys: pytest.CaptureFixture[str]
) -> None:
    fb = tmp_path / "feedback.jsonl"
    mark = {
        "run_id": "run-x1",
        "task_id": "x1",
        "model_id": "m1",
        "verdict": "bad",
        "note": "a mano",
        "source": "human",
        "created_at": "2026-12-01T00:00:00+00:00",
    }
    fb.write_text(json.dumps(mark) + "\n", encoding="utf-8")
    pb_path = tmp_path / "playbook.yaml"
    argv = ["ace", "reflect", "--eval", str(eval_dir), "--feedback", str(fb), "--playbook", str(pb_path)]
    assert _run(argv, prices) == 0
    assert "solo ve dev" in capsys.readouterr().err
    assert not pb_path.exists()


def test_reflect_live_paid_requires_yes(tmp_path: Path, eval_dir: Path, prices: PriceTable) -> None:
    fb = tmp_path / "feedback.jsonl"
    assert _run(["ace", "marks", "--eval", str(eval_dir), "--out", str(fb)], prices) == 0
    argv = ["ace", "reflect", "--eval", str(eval_dir), "--feedback", str(fb), "--mode", "live"]
    argv += ["--reflector", "claude-haiku-5-5", "--playbook", str(tmp_path / "pb.yaml")]
    assert _run(argv, prices) == 2

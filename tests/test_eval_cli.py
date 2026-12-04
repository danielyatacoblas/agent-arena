"""CLI de evaluación de punta a punta en modo fake (sin red), con suites inyectadas."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from arena.cli import main
from arena.evals import commands
from arena.evals.models import EvalTask, Suite
from arena.evals.runner import load_report
from arena.trace.store import TraceStore

TASKS = [
    EvalTask(
        id=f"agente-{i:03d}",
        system="Eres un asistente.",
        prompt=f"Pregunta {i}: responde en una frase.",
        rubric="La respuesta es correcta y breve.",
        expected=f"respuesta {i}",
    )
    for i in range(3)
]
SUITE = Suite(name="agente", version_hash="sha256:test", tasks=TASKS)


@pytest.fixture(autouse=True)
def fake_suites(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(
        names: Sequence[str] | None, split: str | None, ids: Sequence[str] | None, limit: int | None
    ) -> tuple[list[Suite], list[EvalTask]]:
        tasks = [t for t in TASKS if ids is None or t.id in ids][: limit or None]
        return [SUITE], tasks

    monkeypatch.setattr(commands, "load_eval_tasks", load)


def test_eval_fake_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "ev"
    assert main(["eval", "--mode", "fake", "--pairwise", "--out", str(out)]) == 0
    report = load_report(out)
    assert report.manifest.mode == "fake"
    assert set(report.manifest.sources.values()) == {"synthetic"}
    assert report.manifest.judges["claude-haiku-5-5"] == "gemini-3.5-flash-lite"
    assert report.manifest.judges["gemini-3.5-flash-lite"] == "claude-haiku-5-5"
    assert len(report.scores) == 9
    assert report.pairwise
    assert len(TraceStore(out).load_jsonl()) == 9
    printed = capsys.readouterr().out
    assert "puntaje_medio" in printed
    assert "deepseek-v4.1-flash-maas" in printed
    assert "synthetic" in printed


def test_eval_live_requires_yes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "ev"
    assert main(["eval", "--out", str(out)]) == 2
    assert "llamadas pagas" in capsys.readouterr().err
    assert not out.exists()


def test_ollama_candidate_without_cross_family_judge_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["eval", "--mode", "ollama", "--models", "ollama/qwen3:4b", "--out", str(tmp_path)])
    assert code == 2
    assert "otra familia" in capsys.readouterr().err


def test_ollama_with_paid_judge_requires_yes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "eval",
            "--mode",
            "ollama",
            "--models",
            "ollama/qwen3:4b",
            "--judges",
            "claude-haiku-5-5",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 2
    assert "claude-haiku-5-5" in capsys.readouterr().err


def test_record_then_replay_cli(tmp_path: Path) -> None:
    cassette = tmp_path / "cassette.json"
    models = "claude-haiku-5-5,ollama/llama3.2:3b"
    args = ["eval", "--models", models, "--judges", "gemini-3.5-flash-lite", "--limit", "2"]
    assert main([*args, "--mode", "fake", "--record", str(cassette), "--out", str(tmp_path / "a")]) == 0
    assert cassette.exists()
    assert main([*args, "--mode", "replay", "--cassette", str(cassette), "--out", str(tmp_path / "b")]) == 0
    a, b = load_report(tmp_path / "a"), load_report(tmp_path / "b")
    assert a.manifest.cassette == str(cassette)
    assert b.manifest.mode == "replay"
    assert set(b.manifest.sources.values()) == {"synthetic"}  # replay conserva el origen honesto
    key = [(s.task_id, s.model_id, s.final_score, s.judge) for s in a.scores]
    assert key == [(s.task_id, s.model_id, s.final_score, s.judge) for s in b.scores]


def test_playbook_with_proposed_rules_warns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    playbook = tmp_path / "playbook.yaml"
    rule = {"proposed_by": "claude-haiku-5-5", "created_at": "2026-12-04T00:00:00+00:00"}
    playbook.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {"id": "r1", "text": "Confirma la fecha.", "status": "approved", **rule},
                    {"id": "r2", "text": "Cita la fuente.", "status": "proposed", **rule},
                    {"id": "r3", "text": "Regla rechazada.", "status": "rejected", **rule},
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    base = ["eval", "--mode", "fake", "--models", "claude-haiku-5-5", "--playbook", str(playbook)]
    assert main([*base, "--out", str(tmp_path / "a")]) == 0
    assert load_report(tmp_path / "a").manifest.playbook == ["Confirma la fecha."]
    assert "ADVERTENCIA" not in capsys.readouterr().err
    assert main([*base, "--include-proposed", "--out", str(tmp_path / "b")]) == 0
    assert load_report(tmp_path / "b").manifest.playbook == ["Confirma la fecha.", "Cita la fuente."]
    assert "ADVERTENCIA" in capsys.readouterr().err


def test_label_and_judge_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ev"
    assert main(["eval", "--mode", "fake", "--models", "claude-haiku-5-5", "--out", str(out)]) == 0

    assert main(["judge-report", "--eval", str(out)]) == 0
    pending = (out / "judge_report.json").read_text(encoding="utf-8")
    assert '"pending_labels"' in pending
    capsys.readouterr()

    answers = iter(["p", "f", "p"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert main(["label", "--eval", str(out), "--labeler", "daniel", "--n", "3"]) == 0
    label_out = capsys.readouterr().out
    assert "3 etiquetas guardadas" in label_out
    assert "Puntaje sintético" not in label_out  # la razón del juez nunca se muestra

    report_path = tmp_path / "audit.json"
    assert main(["judge-report", "--eval", str(out), "--out", str(report_path)]) == 0
    audit = report_path.read_text(encoding="utf-8")
    assert '"status": "ok"' in audit
    assert '"n_labels": 3' in audit

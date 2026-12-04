"""Marcas desde checks (solo dev) y Reflector (nunca ve test, parsea y limita reglas)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arena.evals.models import CheckResult
from arena.learn.feedback import FeedbackStore, marks_from_checks
from arena.learn.models import MAX_RULE_CHARS
from arena.learn.reflector import (
    REFLECTOR_SYSTEM,
    SYNTHETIC_PREFIX,
    Reflector,
    parse_rules,
    rule_id,
    synthetic_reflector_provider,
)
from arena.providers.fake import ScriptedProvider, ScriptedTurn
from tests.test_learn_support import STAMP, make_mark, make_report, make_rule, make_run, make_score, make_task


def test_marks_only_from_failed_dev_tasks() -> None:
    failed = CheckResult(name="reserva_creada", type="contains", passed=False, detail="falta R-0001")
    report = make_report(
        "e1",
        [
            make_score("d1", 0.2, split="dev", checks=[failed]),
            make_score("d2", 0.9, split="dev"),
            make_score("x1", 0.1, split="test"),
        ],
    )
    marks = marks_from_checks(report, created_at=STAMP)
    assert [m.task_id for m in marks] == ["d1"]
    assert marks[0].verdict == "bad"
    assert marks[0].source == "checks"
    assert "reserva_creada" in marks[0].note
    assert "falta R-0001" in marks[0].note


def test_marks_refuse_test_split() -> None:
    with pytest.raises(ValueError, match="dev"):
        marks_from_checks(make_report("e1", [make_score("x1", 0.1)]), split="test")


def test_feedback_store_roundtrip(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "fb.jsonl")
    assert store.load() == []
    store.add(make_mark())
    store.add_many([make_mark(run_id="run-t2", task_id="t2")])
    assert [m.run_id for m in store.load()] == ["run-t1", "run-t2"]


def test_parse_rules_is_robust() -> None:
    long_rule = "x" * (MAX_RULE_CHARS + 1)
    raw = (
        "Claro, aquí van:\n```json\n"
        + json.dumps({"reglas": [{"texto": "  Reintenta  una vez si la tool falla. "}, {"texto": ""}, long_rule]})
        + "\n```"
    )
    assert parse_rules(raw) == ["Reintenta una vez si la tool falla."]
    assert parse_rules('{"rules": ["Confirma la fecha."]}') == ["Confirma la fecha."]
    assert parse_rules("sin json") == []
    assert parse_rules('{"otra": 1}') == []


def test_rule_id_is_deterministic() -> None:
    assert rule_id("Confirma la fecha.") == rule_id("  confirma   la FECHA. ")
    assert rule_id("a").startswith("R")
    assert len(rule_id("a")) == 9


async def test_reflector_refuses_test_tasks() -> None:
    provider = ScriptedProvider([ScriptedTurn(text='{"reglas": []}')])
    reflector = Reflector(provider, "m-reflector")
    with pytest.raises(ValueError, match="dev"):
        await reflector.propose(make_mark(), make_run(), make_task(split="test"), [])
    assert provider.requests == []  # no se envió nada al modelo


async def test_reflector_proposes_limited_rules_with_evidence() -> None:
    rules_json = {"reglas": [{"texto": f"Regla número {i}."} for i in range(5)] + [{"texto": "Regla número 0."}]}
    provider = ScriptedProvider([ScriptedTurn(text=json.dumps(rules_json, ensure_ascii=False))])
    reflector = Reflector(provider, "m-reflector", clock=lambda: STAMP)
    existing = [make_rule("Confirma la fecha antes de reservar.")]
    rules = await reflector.propose(make_mark(), make_run(), make_task(), existing)
    assert [r.text for r in rules] == ["Regla número 0.", "Regla número 1.", "Regla número 2."]
    assert all(r.status == "proposed" and r.approved_by is None for r in rules)
    assert all(r.evidence == ["run-t1"] and r.proposed_by == "m-reflector" for r in rules)
    request = provider.requests[0]
    assert request.system == REFLECTOR_SYSTEM
    prompt = request.messages[0].text  # type: ignore[union-attr]
    for fragment in ("crear_reserva", "ERROR", "No pude reservar.", "reserva_creada", "R-0001", "Confirma la fecha"):
        assert fragment in prompt


async def test_reflector_rejects_mismatched_mark() -> None:
    reflector = Reflector(ScriptedProvider([]), "m")
    with pytest.raises(ValueError, match="no coinciden"):
        await reflector.propose(make_mark(task_id="otra"), make_run(), make_task(), [])


async def test_synthetic_reflector_marks_rules_as_synthetic() -> None:
    mark = make_mark()
    reflector = Reflector(synthetic_reflector_provider([mark]), "reflector-sintetico")
    rules = await reflector.propose(mark, make_run(), make_task(), [])
    assert len(rules) == 1
    assert rules[0].text.startswith(SYNTHETIC_PREFIX)
    assert reflector.source == "synthetic"
    assert rules[0].proposed_source == "synthetic"  # el origen viaja con la regla al reporte ACE

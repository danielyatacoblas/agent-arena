"""Antes/después en test: delta, IC pareado, tareas arregladas/rotas, costo y honestidad de la nota."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest

from arena.agent.loop import system_with_playbook
from arena.learn.abtest import UNAPPROVED_NOTE, ace_report, estimate_extra_prompt_tokens
from arena.learn.models import AceReport, Rule
from tests.test_learn_support import make_report, make_rule, make_score

APPROVED = [make_rule("Confirma la fecha.", status="approved").model_copy(update={"approved_by": "Daniel"})]


def _report(rules: Sequence[Rule] = APPROVED, **kwargs: Any) -> AceReport:
    return ace_report(rules=rules, model_id="m1", reflector_model="r", reflector_source="synthetic", **kwargs)


def test_conclusive_improvement_test_only() -> None:
    before = make_report(
        "b",
        [make_score(f"t{i}", 0.5, cost=0.01) for i in range(10)]
        + [make_score("solo-antes", 0.0), make_score("d1", 0.0, split="dev"), make_score("t0", 0.0, model="m2")],
    )
    after = make_report(
        "a",
        [make_score(f"t{i}", 0.9, cost=0.012) for i in range(10)]
        + [make_score("solo-despues", 1.0), make_score("d1", 1.0, split="dev"), make_score("t0", 1.0, model="m2")],
    )
    rep = _report(before=before, after=after)
    assert rep.split == "test"
    assert rep.before.n_tasks == rep.after.n_tasks == 10
    assert rep.before.mean_score == pytest.approx(0.5)
    assert rep.after.pass_rate == 1.0
    assert rep.before.pass_rate == 0.0
    assert rep.delta_mean == pytest.approx(0.4)
    assert rep.delta_ci == pytest.approx([0.4, 0.4])
    assert rep.conclusive is True
    assert rep.fixed_tasks == sorted(f"t{i}" for i in range(10))
    assert rep.broken_tasks == []
    assert rep.extra_cost_usd == pytest.approx(0.02)
    assert rep.eval_id_before == "b"
    assert rep.eval_id_after == "a"
    block = system_with_playbook("", ["Confirma la fecha."])
    assert rep.extra_prompt_tokens == math.ceil(len(block) / 4) * 10
    assert rep.rules_status_note.startswith("reglas aprobadas por una persona")
    assert "Daniel" in rep.rules_status_note


def test_non_conclusive_when_ci_crosses_zero() -> None:
    before = make_report("b", [make_score(f"t{i}", 0.5) for i in range(20)])
    after = make_report("a", [make_score(f"t{i}", 0.8 if i % 2 else 0.2, cost=None) for i in range(20)])
    rep = _report(before=before, after=after, seed=3)
    low, high = rep.delta_ci
    assert low < 0 < high
    assert rep.conclusive is False
    assert rep.delta_mean == pytest.approx(0.0)
    assert rep.fixed_tasks == sorted(f"t{i}" for i in range(20) if i % 2)
    assert rep.after.cost_usd is None
    assert rep.extra_cost_usd is None


def test_ci_is_deterministic_with_seed() -> None:
    before = make_report("b", [make_score(f"t{i}", 0.1 * (i % 7)) for i in range(15)])
    after = make_report("a", [make_score(f"t{i}", 0.1 * ((i * 3) % 7)) for i in range(15)])
    assert _report(before=before, after=after, seed=1).delta_ci == _report(before=before, after=after, seed=1).delta_ci


def test_unapproved_rules_note_is_honest() -> None:
    before = make_report("b", [make_score("t1", 0.2)])
    after = make_report("a", [make_score("t1", 0.9)])
    proposed = [make_rule("Pide el teléfono.")]
    assert UNAPPROVED_NOTE in _report(rules=proposed, before=before, after=after).rules_status_note
    note = _report(rules=proposed, before=before, after=after, rules_status_note="todo bien").rules_status_note
    assert UNAPPROVED_NOTE in note
    assert "todo bien" in note


def test_no_paired_tasks_raises() -> None:
    with pytest.raises(ValueError, match="pareadas"):
        _report(before=make_report("b", [make_score("t1", 0.2)]), after=make_report("a", [make_score("t2", 0.9)]))


def test_extra_tokens_zero_without_rules() -> None:
    assert estimate_extra_prompt_tokens([], 50) == 0

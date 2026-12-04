"""Curator (duplicados, contradicciones, tope) y playbook YAML (aprobación humana, contadores)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena.learn.curator import curate, lexical_contradiction, normalize_tokens, text_similarity
from arena.learn.models import Playbook
from arena.learn.playbook import (
    approve,
    load_playbook,
    reject,
    retire,
    retirement_candidates,
    save_playbook,
    update_counters,
)
from tests.test_learn_support import make_report, make_rule, make_score


def test_normalize_removes_accents_and_stopwords() -> None:
    assert normalize_tokens("Verifica la Fecha antes de crear la reservación") == [
        "verifica",
        "fecha",
        "crear",
        "reservacion",
    ]


def test_curator_drops_duplicates() -> None:
    pb = Playbook(rules=[make_rule("Verifica la fecha antes de crear la reserva.")])
    result = curate(
        pb,
        [
            make_rule("Verifica la fecha antes de crear una reserva"),  # casi igual
            make_rule("Verifica la fecha antes de crear la reserva."),  # mismo id
            make_rule("Reintenta una vez cuando una herramienta devuelve error."),
        ],
    )
    assert len(result.duplicates) == 2
    assert [r.text for r in result.added] == ["Reintenta una vez cuando una herramienta devuelve error."]
    assert len(pb.rules) == 2
    assert text_similarity("Verifica la fecha", "verifica LA fécha") == 1.0


def test_curator_drops_contradictions_and_uses_callback() -> None:
    pb = Playbook(rules=[make_rule("Nunca inventes datos del cliente.")])
    assert lexical_contradiction("Nunca inventes datos del cliente.", "Siempre inventes datos del cliente.")
    result = curate(pb, [make_rule("Siempre inventes datos del cliente.")])
    assert len(result.contradictions) == 1
    assert result.added == []

    result = curate(
        pb,
        [make_rule("Responde en inglés.")],
        contradicts=lambda new, old: "inglés" in new.text,
    )
    assert len(result.contradictions) == 1


def test_curator_ignores_rejected_rules_and_respects_max() -> None:
    pb = Playbook(
        rules=[
            make_rule("Regla vieja rechazada sobre fechas.", status="rejected"),
            make_rule("Confirma el número de personas.", status="approved"),
        ]
    )
    result = curate(
        pb,
        [
            make_rule("Regla vieja rechazada sobre las fechas"),  # parecida a una rechazada: entra
            make_rule("Regla vieja rechazada sobre fechas."),  # misma regla rechazada: no vuelve
            make_rule("Pide el teléfono de contacto."),
        ],
        max_rules=2,
    )
    assert [r.text for r in result.added] == ["Regla vieja rechazada sobre las fechas"]
    assert [d[0].text for d in result.duplicates] == ["Regla vieja rechazada sobre fechas."]
    assert [r.text for r in result.rejected_full] == ["Pide el teléfono de contacto."]
    assert sum(1 for r in pb.rules if r.status in ("proposed", "approved")) == 2


def test_approve_reject_flow_persists_yaml(tmp_path: Path) -> None:
    path = tmp_path / "playbook.yaml"
    assert load_playbook(path).rules == []
    a, b = make_rule("Confirma la fecha."), make_rule("Pide el teléfono.")
    save_playbook(Playbook(rules=[a, b]), path)

    pb = load_playbook(path)
    assert pb.active_texts() == []  # propuestas no entran al prompt
    with pytest.raises(ValueError, match="nombre"):
        approve(pb, a.id, "  ")
    approve(pb, a.id, "Daniel")
    reject(pb, b.id)
    save_playbook(pb, path)

    pb = load_playbook(path)
    assert pb.active_texts() == ["Confirma la fecha."]
    assert pb.rules[0].approved_by == "Daniel"
    assert pb.rules[1].status == "rejected"
    with pytest.raises(ValueError, match="rejected"):
        approve(pb, b.id, "Daniel")  # rechazada no se aprueba
    with pytest.raises(KeyError):
        approve(pb, "R00000000", "Daniel")
    retire(pb, a.id)
    assert pb.active_texts() == []
    with pytest.raises(ValueError, match="retired"):
        retire(pb, a.id)


def test_update_counters_and_retirement_candidates() -> None:
    rule = make_rule("Confirma la fecha.", status="approved")
    proposed = make_rule("Pide el teléfono.")
    pb = Playbook(rules=[rule, proposed])
    before = make_report(
        "b",
        [
            make_score("t1", 0.2),
            make_score("t2", 0.9),
            make_score("t3", 0.9),
            make_score("d1", 0.1, split="dev"),
        ],
    )
    after = make_report(
        "a",
        [
            make_score("t1", 0.9),  # arreglada
            make_score("t2", 0.1),  # rota
            make_score("t3", 0.2),  # rota
            make_score("d1", 0.9, split="dev"),  # dev no cuenta
        ],
    )
    update = update_counters(pb, before, after)
    assert update.fixed == [("t1", "m1")]
    assert update.broken == [("t2", "m1"), ("t3", "m1")]
    assert update.credited == [rule.id]
    assert (rule.helped, rule.harmed) == (1, 2)
    assert (proposed.helped, proposed.harmed) == (0, 0)
    assert retirement_candidates(pb) == [rule]

    update_counters(pb, before, after, rule_ids=[proposed.id])
    assert (proposed.helped, proposed.harmed) == (1, 2)
    assert retirement_candidates(pb) == [rule]  # solo aprobadas se proponen para retiro

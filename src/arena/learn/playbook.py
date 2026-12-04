"""Playbook en YAML: carga, guardado, aprobación humana y contadores helped/harmed.

Una regla solo pasa a ``approved`` con ``approve`` y el nombre de quien aprueba.
Solo las aprobadas entran al prompt (``Playbook.active_texts``).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from arena.evals.models import EvalReport
from arena.learn.models import Playbook, Rule, RuleStatus


def load_playbook(path: str | Path) -> Playbook:
    """Lee el playbook. Si el archivo no existe o está vacío, devuelve uno vacío."""
    p = Path(path)
    if not p.exists():
        return Playbook()
    raw: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        return Playbook()
    return Playbook.model_validate(raw)


def save_playbook(pb: Playbook, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(pb.model_dump(mode="json"), allow_unicode=True, sort_keys=False, width=1000)  # pyright: ignore[reportUnknownMemberType]
    p.write_text(text, encoding="utf-8")


def find_rule(pb: Playbook, rule_id: str) -> Rule:
    for rule in pb.rules:
        if rule.id == rule_id:
            return rule
    raise KeyError(f"no existe la regla {rule_id}")


def _transition(pb: Playbook, rule_id: str, allowed: Collection[RuleStatus], target: RuleStatus) -> Rule:
    rule = find_rule(pb, rule_id)
    if rule.status not in allowed:
        raise ValueError(f"la regla {rule_id} está {rule.status}; solo se puede pasar a {target} desde {list(allowed)}")
    rule.status = target
    return rule


def approve(pb: Playbook, rule_id: str, approver: str) -> Rule:
    """Aprobación humana explícita. Exige el nombre de quien aprueba."""
    name = approver.strip()
    if not name:
        raise ValueError("aprobar exige el nombre de quien aprueba")
    rule = _transition(pb, rule_id, ("proposed",), "approved")
    rule.approved_by = name
    return rule


def reject(pb: Playbook, rule_id: str) -> Rule:
    """Descarta una regla propuesta. Queda en el archivo como historial."""
    return _transition(pb, rule_id, ("proposed",), "rejected")


def retire(pb: Playbook, rule_id: str) -> Rule:
    """Saca del prompt una regla aprobada (p. ej. porque daña más de lo que ayuda)."""
    return _transition(pb, rule_id, ("approved",), "retired")


@dataclass
class CounterUpdate:
    fixed: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])  # (task_id, model_id)
    broken: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    credited: list[str] = field(default_factory=list[str])  # ids de reglas actualizadas


def _passed_by_key(report: EvalReport) -> dict[tuple[str, str], bool]:
    return {(s.task_id, s.model_id): s.passed for s in report.scores if s.split == "test"}


def update_counters(
    pb: Playbook,
    before: EvalReport,
    after: EvalReport,
    *,
    rule_ids: Collection[str] | None = None,
) -> CounterUpdate:
    """Compara ``passed`` en ``test`` por (task_id, model_id) y suma a cada regla evaluada.

    Tarea arreglada (falla antes, pasa después) → ``helped += 1``; rota → ``harmed += 1``.
    Reglas acreditadas: ``rule_ids`` si se pasa; si no, las aprobadas. El crédito es
    conjunto (no aísla el efecto de cada regla). Llamar dos veces con el mismo par
    cuenta dos veces.
    """
    ids = set(rule_ids) if rule_ids is not None else {r.id for r in pb.rules if r.status == "approved"}
    rules = [r for r in pb.rules if r.id in ids]
    b, a = _passed_by_key(before), _passed_by_key(after)
    update = CounterUpdate(credited=[r.id for r in rules])
    for key in sorted(b.keys() & a.keys()):
        if not b[key] and a[key]:
            update.fixed.append(key)
        elif b[key] and not a[key]:
            update.broken.append(key)
    for rule in rules:
        rule.helped += len(update.fixed)
        rule.harmed += len(update.broken)
    return update


def retirement_candidates(pb: Playbook) -> list[Rule]:
    """Reglas aprobadas que dañan más de lo que ayudan (``harmed > helped``): se proponen para retiro."""
    return [r for r in pb.rules if r.status == "approved" and r.harmed > r.helped]

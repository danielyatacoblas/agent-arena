"""Antes/después del playbook, medido SOLO en ``test`` (el Reflector nunca ve ``test``).

Delta del puntaje medio con IC por bootstrap pareado por tarea. Con ~50 tareas el IC
es ancho: si cruza 0 el resultado es "no concluyente".
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from arena.agent.loop import system_with_playbook
from arena.evals.models import EvalReport, TaskScore
from arena.evals.stats import bootstrap_ci, mean
from arena.learn.models import AceReport, Rule, SplitSummary

UNAPPROVED_NOTE = "reglas propuestas, evaluadas antes de la aprobación humana"
APPROVED_NOTE = "reglas aprobadas por una persona"


def status_note_for(rules: Sequence[Rule]) -> str:
    """Nota honesta sobre el estado de las reglas evaluadas."""
    if not rules:
        return "sin reglas"
    if all(r.status == "approved" for r in rules):
        approvers = sorted({r.approved_by for r in rules if r.approved_by})
        return f"{APPROVED_NOTE} ({', '.join(approvers)})" if approvers else APPROVED_NOTE
    pending = sum(1 for r in rules if r.status != "approved")
    return f"{UNAPPROVED_NOTE} ({pending} de {len(rules)} sin aprobar)"


def _test_scores(report: EvalReport, model_id: str) -> dict[str, TaskScore]:
    out: dict[str, TaskScore] = {}
    for score in report.scores:
        if score.split != "test" or score.model_id != model_id:
            continue
        if score.task_id in out:
            raise ValueError(f"tarea {score.task_id} repetida para {model_id} en {report.manifest.eval_id}")
        out[score.task_id] = score
    return out


def _summary(scores: Sequence[TaskScore]) -> SplitSummary:
    n = len(scores)
    costs = [s.cost_usd for s in scores]
    total: float | None = None
    if all(c is not None for c in costs):
        total = round(sum(c for c in costs if c is not None), 10)
    return SplitSummary(
        mean_score=sum(s.final_score for s in scores) / n,
        pass_rate=sum(1 for s in scores if s.passed) / n,
        n_tasks=n,
        cost_usd=total,
    )


def estimate_extra_prompt_tokens(texts: Sequence[str], n_tasks: int) -> int:
    """Estimación: ``ceil(caracteres del bloque / 4)`` por tarea, una llamada por tarea.

    Con varios pasos por corrida el system prompt se reenvía y el costo real es mayor.
    """
    if not texts:
        return 0
    block = system_with_playbook("", texts)
    return math.ceil(len(block) / 4) * n_tasks


def ace_report(
    before: EvalReport,
    after: EvalReport,
    rules: Sequence[Rule],
    *,
    model_id: str,
    reflector_model: str,
    reflector_source: str,
    seed: int = 0,
    rules_status_note: str | None = None,
) -> AceReport:
    """Compara ``before`` y ``after`` para ``model_id`` en las tareas ``test`` presentes en ambos.

    Las tareas sin par se ignoran. ``rules_status_note`` por defecto se calcula del
    estado de las reglas; si alguna no está aprobada, la nota siempre lo dice.
    """
    b, a = _test_scores(before, model_id), _test_scores(after, model_id)
    paired = sorted(b.keys() & a.keys())
    if not paired:
        raise ValueError(f"no hay tareas test pareadas para {model_id} entre los dos reportes")
    b_scores = [b[t] for t in paired]
    a_scores = [a[t] for t in paired]
    # Delta pareado por tarea (después - antes). Se calcula aquí y no con
    # ``paired_bootstrap_delta``, que hoy devuelve antes - después (signo invertido).
    deltas = [a_s.final_score - b_s.final_score for b_s, a_s in zip(b_scores, a_scores, strict=True)]
    interval = bootstrap_ci(deltas, mean, seed=seed)
    note = _honest_note(rules, rules_status_note)
    before_sum, after_sum = _summary(b_scores), _summary(a_scores)
    extra_cost: float | None = None
    if before_sum.cost_usd is not None and after_sum.cost_usd is not None:
        extra_cost = round(after_sum.cost_usd - before_sum.cost_usd, 10)
    return AceReport(
        model_id=model_id,
        model_source=after.manifest.sources.get(model_id, a_scores[0].source),
        reflector_model=reflector_model,
        reflector_source=reflector_source,
        rules_evaluated=list(rules),
        rules_status_note=note,
        before=before_sum,
        after=after_sum,
        delta_mean=interval.estimate,
        delta_ci=interval.as_list(),
        conclusive=interval.low > 0 or interval.high < 0,
        fixed_tasks=[t for t in paired if not b[t].passed and a[t].passed],
        broken_tasks=[t for t in paired if b[t].passed and not a[t].passed],
        extra_prompt_tokens=estimate_extra_prompt_tokens([r.text for r in rules], len(paired)),
        extra_cost_usd=extra_cost,
        eval_id_before=before.manifest.eval_id,
        eval_id_after=after.manifest.eval_id,
    )


def _honest_note(rules: Sequence[Rule], given: str | None) -> str:
    auto = status_note_for(rules)
    if given is None:
        return auto
    if any(r.status != "approved" for r in rules) and UNAPPROVED_NOTE not in given:
        return f"{auto}. {given}"
    return given

"""Auditoría del juez: acuerdo con etiquetas humanas, sesgo de posición, de longitud y autopreferencia.

Sin etiquetas humanas no se inventa nada: ``status="pending_labels"``. Las métricas que no
dependen de etiquetas (posición, longitud, autopreferencia) se calculan igual si hay datos.
"""

from __future__ import annotations

from collections.abc import Sequence

from arena.evals.models import EvalReport, HumanLabel, JudgeAgreement, TaskScore
from arena.evals.stats import cohen_kappa, kappa_ci, mean, spearman

RELIABLE_KAPPA = 0.6
JUDGE_PASS = 0.5  # el juez "aprueba" si score >= 0.5 (raw >= 3)
MIN_LABELS_NOTE = 30


def _judged(scores: Sequence[TaskScore]) -> dict[tuple[str, str], tuple[float, TaskScore]]:
    """(task_id, model_id) -> (puntaje del juez, TaskScore), solo para tareas juzgadas."""
    return {(s.task_id, s.model_id): (s.judge.score, s) for s in scores if s.judge is not None}


def judge_agreement(
    report: EvalReport,
    labels: Sequence[HumanLabel],
    *,
    seed: int = 0,
    self_pref_report: EvalReport | None = None,
) -> JudgeAgreement:
    """Acuerdo juez-humano con kappa de Cohen e IC bootstrap.

    ``self_pref_report``: la misma evaluación juzgada por un juez de la MISMA familia del
    candidato; ``self_preference_delta`` = su puntaje medio menos el del juez cruzado.
    """
    manifest = report.manifest
    notes: list[str] = []
    judged = _judged(report.scores)

    # Sesgo de posición: pares cuyo veredicto cambia al invertir el orden.
    n_pairs = len(report.pairwise)
    positional = sum(1 for p in report.pairwise if p.inconsistent) / n_pairs if n_pairs else None

    # Sesgo de longitud: ¿el juez premia respuestas largas?
    judged_list = list(judged.values())
    length_corr = (
        spearman([j for j, _ in judged_list], [float(s.output_chars) for _, s in judged_list])
        if len(judged_list) >= 3
        else None
    )
    if length_corr is not None and length_corr >= 0.5:
        notes.append(f"posible sesgo de longitud (Spearman {length_corr:.2f})")

    self_delta: float | None = None
    if self_pref_report is not None:
        other = _judged(self_pref_report.scores)
        common = sorted(set(other) & set(judged))
        if common:
            self_delta = mean([other[k][0] for k in common]) - mean([judged[k][0] for k in common])
        else:
            notes.append("autopreferencia: sin ítems juzgados en común")

    # Etiquetas humanas de ESTA evaluación; la última etiqueta de cada ítem manda.
    own = [label for label in labels if label.eval_id == manifest.eval_id]
    if len(own) < len(labels):
        notes.append(f"{len(labels) - len(own)} etiquetas de otras evaluaciones ignoradas")
    latest: dict[tuple[str, str], HumanLabel] = {}
    for label in own:
        latest[(label.task_id, label.model_id)] = label
    matched = [(latest[k], judged[k]) for k in sorted(latest) if k in judged]

    base: dict[str, object] = {
        "eval_id": manifest.eval_id,
        "judge_models": sorted(set(manifest.judges.values())),
        "n_labels": len(matched),
        "positional_inconsistency_rate": positional,
        "n_pairs": n_pairs,
        "length_correlation": length_corr,
        "self_preference_delta": self_delta,
    }
    if not matched:
        if own:
            notes.append("hay etiquetas pero ninguna coincide con una tarea juzgada")
        notes.append("faltan etiquetas humanas: corre `arena label` (a ciegas) antes de confiar en el juez")
        return JudgeAgreement.model_validate({**base, "status": "pending_labels", "notes": notes})

    human = [label.label == "pass" for label, _ in matched]
    machine = [judge_score >= JUDGE_PASS for _, (judge_score, _) in matched]
    kappa = cohen_kappa(human, machine)
    interval = kappa_ci(human, machine, seed=seed)
    reliable = kappa >= RELIABLE_KAPPA
    if not reliable:
        notes.append(f"juez no confiable: kappa {kappa:.2f} < {RELIABLE_KAPPA}")
    if len(matched) < MIN_LABELS_NOTE:
        notes.append(f"solo {len(matched)} etiquetas: el IC de kappa es ancho")
    return JudgeAgreement.model_validate(
        {
            **base,
            "status": "ok",
            "kappa": kappa,
            "kappa_ci": interval.as_list(),
            "agreement_rate": sum(1 for h, m in zip(human, machine, strict=True) if h == m) / len(matched),
            "reliable": reliable,
            "notes": notes,
        }
    )

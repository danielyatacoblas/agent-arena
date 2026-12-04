"""Checks deterministas: registro por tipo, ejecución segura y puntaje.

Cada check recibe ``(spec, task, run)`` y devuelve un ``CheckResult``. ``run_checks``
nunca lanza: un tipo desconocido o un check que falla por un bug cuenta como no aprobado.
"""

from __future__ import annotations

from collections.abc import Callable

from arena.evals.models import CheckResult, CheckSpec, EvalTask
from arena.evals.scorers import agentic, structured, text
from arena.evals.scorers._util import extract_json, normalize, result
from arena.trace.schema import RunTrace

CheckFn = Callable[[CheckSpec, EvalTask, RunTrace], CheckResult]

CHECKS: dict[str, CheckFn] = {**structured.CHECKS, **text.CHECKS, **agentic.CHECKS}


def run_check(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    fn = CHECKS.get(spec.type)
    if fn is None:
        return result(spec, False, f"tipo de check desconocido: {spec.type}")
    try:
        return fn(spec, task, run)
    except Exception as exc:  # contrato: un check roto no tumba la evaluación
        return result(spec, False, f"error en el check: {type(exc).__name__}: {exc}")


def run_checks(task: EvalTask, run: RunTrace) -> list[CheckResult]:
    return [run_check(spec, task, run) for spec in task.checks]


def check_score(results: list[CheckResult]) -> float | None:
    """Fracción de checks aprobados; ``None`` si no hay checks."""
    if not results:
        return None
    return sum(1 for r in results if r.passed) / len(results)


__all__ = ["CHECKS", "CheckFn", "check_score", "extract_json", "normalize", "run_check", "run_checks"]

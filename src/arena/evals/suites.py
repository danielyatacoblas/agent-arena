"""Carga y validación de suites de evaluación (``datasets/suites/<suite>.yaml``).

Formato: ``{suite: <nombre>, tasks: [<EvalTask>...]}``. La huella ``version_hash``
cambia si cambia cualquier campo de cualquier tarea, así una corrida sabe con qué
versión exacta de la suite se midió.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from arena.agent.simenv import ENVIRONMENTS
from arena.evals.models import SUITES, EvalTask, Split, Suite
from arena.evals.scorers import CHECKS


class SuiteError(ValueError):
    """Suite mal formada: ids repetidos, entorno o tipo de check desconocido, etc."""


def datasets_root() -> Path:
    """``ARENA_DATASETS`` si está definida; si no, ``datasets/`` en la raíz del repo."""
    env = os.environ.get("ARENA_DATASETS")
    return Path(env) if env else Path(__file__).resolve().parents[3] / "datasets"


DATASETS_ROOT = datasets_root()


def suite_hash(tasks: Iterable[EvalTask]) -> str:
    payload = json.dumps(
        [t.model_dump(mode="json") for t in tasks], sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_tasks(tasks: Sequence[EvalTask], where: str) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise SuiteError(f"{where}: id repetido {task.id}")
        seen.add(task.id)
        if task.env not in ENVIRONMENTS:
            raise SuiteError(f"{where}: {task.id} usa un entorno desconocido '{task.env}'")
        for check in task.checks:
            if check.type not in CHECKS:
                raise SuiteError(f"{where}: {task.id} usa un tipo de check desconocido '{check.type}'")


def load_suite(name: str, root: str | Path | None = None) -> Suite:
    path = Path(root) if root is not None else datasets_root()
    file = path / "suites" / f"{name}.yaml"
    if not file.is_file():
        raise SuiteError(f"no existe la suite '{name}' en {file}")
    raw: Any = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SuiteError(f"{file}: se esperaba un mapa con 'suite' y 'tasks'")
    data = cast(dict[str, Any], raw)
    if data.get("suite") != name:
        raise SuiteError(f"{file}: 'suite' debe ser '{name}', es {data.get('suite')!r}")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise SuiteError(f"{file}: 'tasks' debe ser una lista no vacía")
    tasks: list[EvalTask] = []
    for item in cast(list[Any], raw_tasks):
        if not isinstance(item, dict):
            raise SuiteError(f"{file}: cada tarea debe ser un mapa")
        fields = {"suite": name, **cast(dict[str, Any], item)}
        if fields["suite"] != name:
            raise SuiteError(f"{file}: la tarea {fields.get('id')} declara la suite {fields['suite']!r}")
        tasks.append(EvalTask.model_validate(fields))
    validate_tasks(tasks, str(file))
    return Suite(name=name, version_hash=suite_hash(tasks), tasks=tasks)


def load_suites(names: Sequence[str] | None = None, root: str | Path | None = None) -> list[Suite]:
    """Carga varias suites (por defecto todas, en el orden de ``SUITES``). Los ids son únicos entre suites."""
    suites = [load_suite(n, root) for n in (names if names is not None else SUITES)]
    validate_tasks([t for s in suites for t in s.tasks], "suites")
    return suites


def select_tasks(
    suites: Sequence[Suite],
    *,
    split: Split | None = None,
    ids: Iterable[str] | None = None,
    limit_per_suite: int | None = None,
) -> list[EvalTask]:
    """Filtra en orden determinista: suites en el orden dado y tareas en el orden del archivo.

    ``limit_per_suite`` se aplica después de filtrar por split e ids. Un id pedido
    que no existe es un error.
    """
    wanted = set(ids) if ids is not None else None
    if wanted is not None:
        known = {t.id for s in suites for t in s.tasks}
        unknown = sorted(wanted - known)
        if unknown:
            raise SuiteError(f"ids desconocidos: {', '.join(unknown)}")
    selected: list[EvalTask] = []
    for suite in suites:
        picked = [t for t in suite.tasks if (split is None or t.split == split) and (wanted is None or t.id in wanted)]
        if limit_per_suite is not None:
            picked = picked[: max(limit_per_suite, 0)]
        selected.extend(picked)
    return selected

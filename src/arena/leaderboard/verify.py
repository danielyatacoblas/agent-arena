"""``arena verify``: rehace una evaluación en replay y compara el leaderboard con el guardado.

Repite las mismas tareas (``manifest.task_ids``), modelos, jueces, semilla, pesos y playbook
contra el cassette, sin red ni gasto. Las diferencias se listan por ruta
(p. ej. ``rows[candidate=ollama/qwen3:4b].mean_score``). Compara el ``leaderboard.json`` de
una sola evaluación (el que escribe ``arena leaderboard``), no uno combinado.

La latencia de corrida usa el reloj de pared, que en replay no se reproduce: se ignora.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from arena.evals.models import EvalManifest, EvalReport
from arena.leaderboard.build import Leaderboard, build_leaderboard, comparable_dict, load_report
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunTrace

# Campos que cambian legítimamente al reproducir (cuándo, cómo y con qué cassette se corrió).
# Procedencia, no resultado: cuándo, cómo y con qué versión se grabó.
IGNORED_PATHS = frozenset({"manifest.created_at", "manifest.mode", "manifest.cassette", "manifest.arena_version"})
# Reloj de pared: el replay no espera la latencia grabada entre pasos.
IGNORED_KEYS = frozenset({"latency_ms_p50", "latency_ms_p90"})
FLOAT_TOLERANCE = 1e-9

RerunFn = Callable[[EvalManifest, Path, PriceTable, Path], tuple[EvalReport, Mapping[str, RunTrace]]]


@dataclass
class VerifyResult:
    ok: bool
    differences: list[str] = field(default_factory=list[str])


def _fmt(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _keyed(items: list[Any]) -> dict[str, Any] | None:
    """Listas de filas con ``candidate_id`` (o ``model_id``) se comparan por candidato, no por posición."""
    if not items or not all(isinstance(i, dict) and ("candidate_id" in i or "model_id" in i) for i in items):
        return None
    rows = cast(list[dict[str, Any]], items)
    keys = [f"candidate={r.get('candidate_id') or r.get('model_id')}" for r in rows]
    if len(set(keys)) != len(keys):
        return None
    return dict(zip(keys, rows, strict=True))


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def compare(
    expected: Any,
    actual: Any,
    path: str = "",
    *,
    ignore_paths: frozenset[str] = IGNORED_PATHS,
    ignore_keys: frozenset[str] = IGNORED_KEYS,
    tol: float = FLOAT_TOLERANCE,
) -> list[str]:
    """Diferencias entre dos estructuras JSON, como ``ruta: esperado X, obtenido Y``."""
    if path in ignore_paths:
        return []
    out: list[str] = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        exp = cast(dict[str, Any], expected)
        act = cast(dict[str, Any], actual)
        for key in sorted(set(exp) | set(act)):
            if key in ignore_keys:
                continue
            sub = f"{path}.{key}" if path else key
            if key not in act:
                out.append(f"{sub}: falta en la reproducción")
            elif key not in exp:
                out.append(f"{sub}: sobra en la reproducción ({_fmt(act[key])})")
            else:
                out += compare(exp[key], act[key], sub, ignore_paths=ignore_paths, ignore_keys=ignore_keys, tol=tol)
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        exp_list = cast(list[Any], expected)
        act_list = cast(list[Any], actual)
        exp_keyed, act_keyed = _keyed(exp_list), _keyed(act_list)
        if exp_keyed is not None and act_keyed is not None:
            exp_order, act_order = list(exp_keyed), list(act_keyed)
            if exp_order != act_order and set(exp_order) == set(act_order):
                out.append(f"{path}: orden distinto: esperado {exp_order}, obtenido {act_order}")
            for key in sorted(set(exp_keyed) | set(act_keyed)):
                sub = f"{path}[{key}]"
                if key not in act_keyed:
                    out.append(f"{sub}: falta en la reproducción")
                elif key not in exp_keyed:
                    out.append(f"{sub}: sobra en la reproducción")
                else:
                    out += compare(
                        exp_keyed[key], act_keyed[key], sub, ignore_paths=ignore_paths, ignore_keys=ignore_keys, tol=tol
                    )
            return out
        if len(exp_list) != len(act_list):
            return [f"{path}: largo esperado {len(exp_list)}, obtenido {len(act_list)}"]
        for i, (e, a) in enumerate(zip(exp_list, act_list, strict=True)):
            out += compare(e, a, f"{path}[{i}]", ignore_paths=ignore_paths, ignore_keys=ignore_keys, tol=tol)
        return out
    if isinstance(expected, bool) or isinstance(actual, bool):
        if expected is actual:
            return []
    elif _is_number(expected) and _is_number(actual):
        if abs(float(cast(float, expected)) - float(cast(float, actual))) <= tol:
            return []
    elif expected == actual:
        return []
    return [f"{path}: esperado {_fmt(expected)}, obtenido {_fmt(actual)}"]


def compare_leaderboards(expected: Leaderboard, actual: Leaderboard) -> list[str]:
    return compare(comparable_dict(expected), comparable_dict(actual))


def _rerun_replay(
    manifest: EvalManifest, cassette: Path, prices: PriceTable, store_dir: Path
) -> tuple[EvalReport, Mapping[str, RunTrace]]:
    """Rehace la evaluación en replay. Importa runner, suites y juez solo aquí (sin acoplar)."""
    from arena.providers.replay import Cassette, ReplayProvider
    from arena.trace.store import TraceStore

    runner: Any = importlib.import_module("arena.evals.runner")
    suites_mod: Any = importlib.import_module("arena.evals.suites")
    judge_mod: Any = importlib.import_module("arena.evals.judge")

    tape = Cassette.load(cassette)
    suites: Any = suites_mod.load_suites(names=list(manifest.suites))
    tasks: Any = suites_mod.select_tasks(suites, ids=manifest.task_ids)
    # Una instancia por nombre de proveedor grabado: candidatos y jueces comparten la cola,
    # como en la corrida original. El nombre sale del cassette (es parte del hash).
    replays: dict[str, ReplayProvider] = {}

    def replay_for(model: str) -> ReplayProvider:
        name = tape.provider_for_model(model) or prices.provider_for(model)
        if name not in replays:
            replays[name] = ReplayProvider(tape, name)
        return replays[name]

    candidates = [(replay_for(m), m) for m in manifest.models]
    judges: dict[str, tuple[Any, str]] = {
        model: (judge_mod.LLMJudge(replay_for(judge), judge, prices), judge) for model, judge in manifest.judges.items()
    }

    def judge_for_model(model: str) -> tuple[Any, str]:
        # Mismo contrato que el runner: modelo candidato -> (juez, id del juez).
        return judges[model]

    result: Any = runner.run_eval(
        suites,
        candidates,
        prices,
        judge_for_model=judge_for_model if judges else None,
        mode="replay",
        seed=manifest.seed,
        weights=manifest.weights,
        store_dir=store_dir,
        playbook=manifest.playbook,
        tasks=tasks,
        cassette=str(cassette),
        eval_id=manifest.eval_id,
    )
    if inspect.isawaitable(result):
        result = asyncio.run(cast(Any, result))
    report = cast(EvalReport, result)
    runs = {r.run_id: r for r in TraceStore(store_dir).load_jsonl()}
    return report, runs


def _suite_hash_differences(stored: EvalManifest, replayed: EvalManifest) -> list[str]:
    diffs: list[str] = []
    for name, digest in sorted(stored.suites.items()):
        now = replayed.suites.get(name)
        if now != digest:
            diffs.append(f"manifest.suites.{name}: la suite cambió desde la corrida ({digest[:12]} -> {now})")
    return diffs


def verify(
    eval_dir: str | Path,
    cassette: str | Path,
    prices: PriceTable,
    *,
    rerun: RerunFn | None = None,
) -> VerifyResult:
    """Reproduce ``eval_dir`` con ``cassette`` y compara contra ``eval_dir/leaderboard.json``."""
    root = Path(eval_dir)
    report = load_report(root)
    lb_path = root / "leaderboard.json"
    if not lb_path.exists():
        return VerifyResult(False, [f"falta {lb_path}: corre antes `arena leaderboard --eval {root}`"])
    stored = Leaderboard.model_validate_json(lb_path.read_text(encoding="utf-8"))
    tape = Path(cassette)
    if not tape.exists():
        return VerifyResult(False, [f"no existe el cassette {tape}"])

    do_rerun = rerun or _rerun_replay
    with tempfile.TemporaryDirectory(prefix="arena-verify-") as tmp:
        replayed, runs = do_rerun(report.manifest, tape, prices, Path(tmp))

    pending = [r.model_id for r in stored.rows if r.status == "pending_real_run"]
    labels = {r.config_label for r in stored.rows if r.status == "measured"}
    config_label = labels.pop() if len(labels) == 1 else None
    rebuilt = build_leaderboard(
        replayed,
        runs,
        prices,
        pending_models=pending,
        reference_model=stored.reference_model,
        generated_at=stored.generated_at,
        config_label=config_label,
    )
    differences = _suite_hash_differences(report.manifest, replayed.manifest)
    differences += compare_leaderboards(stored, rebuilt)
    return VerifyResult(not differences, differences)

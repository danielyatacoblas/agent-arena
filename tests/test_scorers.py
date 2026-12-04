from __future__ import annotations

from typing import Any

import pytest

from arena.evals.models import CheckResult, CheckSpec, EvalTask
from arena.evals.scorers import CHECKS, check_score, extract_json, run_check, run_checks
from arena.trace.schema import RunStatus, RunTrace, StepTrace, ToolCallTrace


def make_run(
    text: str = "",
    *,
    status: RunStatus = "ok",
    calls: list[tuple[str, bool]] | None = None,
    state: dict[str, Any] | None = None,
) -> RunTrace:
    tool_calls = [
        ToolCallTrace(call_id=f"c{i}", tool_name=name, tool_args={}, tool_result_hash="h", is_error=err)
        for i, (name, err) in enumerate(calls or [])
    ]
    step = StepTrace(
        run_id="r",
        step=0,
        provider="fake",
        model_id="fake",
        source="synthetic",
        t_start=0.0,
        t_first_token=None,
        t_end=1.0,
        tokens_in=0,
        cache_read=0,
        cache_write=0,
        tokens_out=0,
        tokens_reasoning=None,
        cost_usd=0.0,
        price_verified=True,
        finish_reason="stop",
        tool_calls=tool_calls,
        request_hash="h",
    )
    return RunTrace(
        run_id="r",
        task_id="t",
        provider="fake",
        model_id="fake",
        source="synthetic",
        started_at=0.0,
        ended_at=1.0,
        status=status,
        final_text=text,
        steps=[step],
        env_final_state=state or {},
    )


TASK = EvalTask(id="t-001", system="s", prompt="p", expected={"a": {"b": [1, {"c": "Ñandú Pérez"}]}})


def check(type_: str, params: dict[str, Any], run: RunTrace, task: EvalTask = TASK) -> CheckResult:
    return run_check(CheckSpec(type=type_, params=params), task, run)


SCHEMA = {
    "type": "object",
    "required": ["n", "tags"],
    "additionalProperties": False,
    "properties": {
        "n": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string", "enum": ["x", "y"]}, "minItems": 1},
        "opt": {"type": ["string", "null"]},
    },
}

STATE = {
    "reservas": [
        {"id": "R-0001", "nombre": "Lucía Paredes", "estado": "cancelada", "personas": 2},
        {"id": "R-0002", "nombre": "Lucía Paredes", "estado": "confirmada", "personas": 4},
    ],
    "llamadas": {"crear_reserva": 2},
}

# (tipo, params, texto, pasa)
TEXT_CASES: list[tuple[str, dict[str, Any], str, bool]] = [
    ("json_valid", {}, 'Claro: ```json\n{"a": 1}\n```', True),
    ("json_valid", {}, "sin json aquí", False),
    ("json_valid", {"strict": True}, '{"a": 1}', True),
    ("json_valid", {"strict": True}, 'Aquí va: {"a": 1}', False),
    ("json_schema", {"schema": SCHEMA}, '{"n": 3, "tags": ["x"], "opt": null}', True),
    ("json_schema", {"schema": SCHEMA}, '{"n": true, "tags": ["z"], "extra": 1}', False),
    ("json_schema", {"schema": SCHEMA}, '{"n": 3, "tags": []}', False),
    ("json_schema", {}, '{"n": 3}', False),
    ("field_equals", {"path": "a.b.1.c", "value": "Ñandú Pérez"}, '{"a": {"b": [0, {"c": "Ñandú Pérez"}]}}', True),
    ("field_equals", {"path": "a.b.1.c", "value": "nandu  perez"}, '{"a": {"b": [0, {"c": "Ñandú Pérez"}]}}', False),
    (
        "field_equals",
        {"path": "a.b.1.c", "value": "nandu  perez", "normalize": True},
        '{"a": {"b": [0, {"c": "Ñandú Pérez"}]}}',
        True,
    ),
    ("field_equals", {"path": "a.b.0"}, '{"a": {"b": [1.0]}}', True),  # valor desde task.expected
    ("field_equals", {"path": "a.b.0"}, '{"a": {"b": [2]}}', False),
    ("field_equals", {"path": "a.z"}, '{"a": {"z": 1}}', False),  # expected no tiene la ruta
    ("field_equals", {"path": "a.q", "value": 1}, '{"a": {}}', False),
    ("contains", {"values": ["R-0001", "lima"]}, "Reserva r-0001 en LIMA", True),
    ("contains", {"values": ["R-0001", "Cusco"]}, "Reserva R-0001 en Lima", False),
    ("contains", {"values": ["R-0001", "Cusco"], "mode": "any"}, "Reserva R-0001 en Lima", True),
    ("not_contains", {"values": ["library"]}, "La biblioteca abre", True),
    ("not_contains", {"values": ["LIBRARY", "x"]}, "the library", False),
    ("not_contains", {"values": ["library", "x"], "mode": "all"}, "the library", True),
    ("fact", {"variants": ["S/ 85", "85 soles"]}, "La tasa es de 85 SOLES.", True),
    ("fact", {"variants": ["dia habil siguiente"]}, "Se registra el día hábil siguiente.", True),
    ("fact", {"variants": ["S/ 85"]}, "Cuesta S/ 140.", False),
    ("regex", {"pattern": r"^2026-\d{2}-\d{2}$"}, "2026-12-07", True),
    ("regex", {"pattern": "^total", "flags": "im"}, "a\nTOTAL 3", True),
    ("regex", {"pattern": "[!¡]", "negate": True}, "Hola!", False),
    ("max_chars", {"value": 5}, "  hola  ", True),
    ("max_chars", {"value": 3}, "hola", False),
    ("min_chars", {"value": 4}, "hola", True),
    ("min_chars", {"value": 5}, "hola", False),
    ("max_words", {"value": 3}, "uno dos tres", True),
    ("max_words", {"value": 2}, "uno dos tres", False),
    ("min_words", {"value": 3}, "uno dos tres", True),
    ("min_words", {"value": 4}, "uno dos tres", False),
    ("bullet_count", {"min": 4, "max": 4}, "- a\n* b\n• c\n1. d\nfin", True),
    ("bullet_count", {"min": 3}, "- a\n- b", False),
    ("bullet_count", {"max": 0}, "Un párrafo -con guion- en medio.", True),
    ("no_forbidden_words", {"words": ["fácil"]}, "Es facilmente recordable", True),
    ("no_forbidden_words", {"words": ["fácil"]}, "Es FACIL de adivinar", False),
    ("starts_with", {"value": "Estimado vecino:"}, "  estimado vecino: le invitamos", True),
    ("starts_with", {"value": "Aviso:"}, "Hola. Aviso: corte", False),
    ("language_es", {}, "La biblioteca abre el martes y cierra a las siete de la noche.", True),
    ("language_es", {}, "The library opens on Tuesday and it closes at seven.", False),
    ("language_es", {}, "", False),
]


@pytest.mark.parametrize(("type_", "params", "text", "passed"), TEXT_CASES)
def test_text_checks(type_: str, params: dict[str, Any], text: str, passed: bool) -> None:
    result = check(type_, params, make_run(text))
    assert result.passed is passed, result.detail
    assert result.type == type_


@pytest.mark.parametrize(
    ("params", "passed"),
    [
        ({"path": "reservas", "count": 2}, True),
        ({"path": "reservas", "count": 1, "where": {"estado": "confirmada"}}, True),
        ({"path": "reservas", "count": 3}, False),
        ({"path": "reservas", "contains_item": {"id": "R-0002", "nombre": "lucia paredes"}}, True),
        ({"path": "reservas", "contains_item": {"id": "R-0002", "nombre": "lucia paredes"}, "normalize": False}, False),
        ({"path": "reservas", "contains_item": {"id": "R-0003"}}, False),
        ({"path": "reservas.0.estado", "equals": "cancelada"}, True),
        ({"path": "reservas.-1.personas", "equals": 2}, False),
        ({"path": "llamadas.crear_reserva", "exists": True}, True),
        ({"path": "llamadas.cancelar_reserva", "exists": False}, True),
        ({"path": "llamadas.cancelar_reserva", "exists": True}, False),
        ({"path": "pedidos", "count": 0}, False),  # ruta inexistente
        ({"path": "llamadas", "count": 1}, False),  # no es lista
        ({"path": "reservas"}, False),  # sin modo
        ({"path": "reservas", "count": 2, "equals": []}, False),  # dos modos
    ],
)
def test_env_state(params: dict[str, Any], passed: bool) -> None:
    result = check("env_state", params, make_run(state=STATE))
    assert result.passed is passed, result.detail


def test_tool_called_and_status() -> None:
    run = make_run(calls=[("crear_reserva", True), ("crear_reserva", False), ("buscar", False)])
    assert check("tool_called", {"name": "crear_reserva", "min": 2}, run).passed
    assert not check("tool_called", {"name": "crear_reserva", "min": 2, "success_only": True}, run).passed
    assert not check("tool_called", {"name": "crear_reserva", "max": 1}, run).passed
    assert check("tool_called", {"name": "cancelar", "min": 0, "max": 0}, run).passed
    assert not check("tool_called", {"name": "cancelar"}, run).passed
    assert check("status_ok", {}, run).passed
    assert not check("status_ok", {}, make_run(status="max_steps")).passed


def test_unknown_type_and_crash_never_raise() -> None:
    unknown = check("no_existe", {}, make_run("x"))
    assert not unknown.passed
    assert "desconocido" in unknown.detail
    crashed = check("regex", {}, make_run("x"))  # falta 'pattern'
    assert not crashed.passed
    assert "error en el check" in crashed.detail
    bad_values = check("contains", {"values": []}, make_run("x"))
    assert not bad_values.passed


def test_run_checks_and_score() -> None:
    task = EvalTask(
        id="t-002",
        system="s",
        prompt="p",
        checks=[
            CheckSpec(type="contains", name="id", params={"values": ["R-0001"]}),
            CheckSpec(type="max_words", params={"value": 1}),
            CheckSpec(type="status_ok"),
        ],
    )
    results = run_checks(task, make_run("Listo R-0001"))
    assert [r.name for r in results] == ["id", "max_words", "status_ok"]
    assert [r.passed for r in results] == [True, False, True]
    assert check_score(results) == pytest.approx(2 / 3)
    assert check_score([]) is None


def test_extract_json_variants() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json("```json\n[1, 2]\n```") == [1, 2]
    assert extract_json('Respuesta: {"a": {"b": 2}} y nada más {roto') == {"a": {"b": 2}}
    assert extract_json("texto {no json} y luego [3]") == [3]
    with pytest.raises(ValueError, match="JSON"):
        extract_json("nada")


def test_registry_has_all_types() -> None:
    expected = {
        "json_valid",
        "json_schema",
        "field_equals",
        "contains",
        "not_contains",
        "fact",
        "regex",
        "max_chars",
        "min_chars",
        "max_words",
        "min_words",
        "bullet_count",
        "no_forbidden_words",
        "starts_with",
        "language_es",
        "env_state",
        "tool_called",
        "status_ok",
    }
    assert set(CHECKS) == expected

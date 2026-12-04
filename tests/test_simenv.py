from __future__ import annotations

import json

from arena.agent.simenv import ReservasEnv, make_env
from arena.agent.tools import execute_tool, validate_arguments
from arena.providers.base import ToolCall


def tools(env: ReservasEnv) -> dict[str, object]:
    return {t.spec.name: t for t in env.tools()}


def run(env: ReservasEnv, name: str, **args: object) -> tuple[dict[str, object], bool]:
    result = execute_tool({t.spec.name: t for t in env.tools()}, ToolCall("c", name, dict(args)))
    return json.loads(result.content), result.is_error


def test_availability_respects_party_size() -> None:
    env = ReservasEnv()
    data, err = run(env, "buscar_disponibilidad", fecha="2026-12-12", personas=4)
    assert not err
    horas = [h["hora"] for h in data["horarios"]]  # type: ignore[index]
    assert "20:00" in horas
    assert "21:00" not in horas  # 0 mesas
    data, _ = run(env, "buscar_disponibilidad", fecha="2026-12-12", personas=5)
    assert "20:00" not in [h["hora"] for h in data["horarios"]]  # type: ignore[index]


def test_create_cancel_and_state() -> None:
    env = ReservasEnv()
    created, err = run(env, "crear_reserva", nombre="Ana", fecha="2026-12-12", hora="20:00", personas=4)
    assert not err
    assert created["id"] == "R-0001"
    full, err = run(env, "crear_reserva", nombre="Luis", fecha="2026-12-12", hora="20:00", personas=2)
    assert err
    assert "sin disponibilidad" in str(full["error"])
    _, err = run(env, "cancelar_reserva", reserva_id="R-0001")
    assert not err
    again, err = run(env, "crear_reserva", nombre="Luis", fecha="2026-12-12", hora="20:00", personas=2)
    assert not err
    assert again["id"] == "R-0002"
    listed, _ = run(env, "listar_reservas", nombre="ana")
    assert listed["reservas"][0]["estado"] == "cancelada"  # type: ignore[index]
    state = env.state()
    assert [r["id"] for r in state["reservas"]] == ["R-0001", "R-0002"]
    assert state["llamadas"]["crear_reserva"] == 3


def test_fault_injection_is_deterministic() -> None:
    env = make_env("reservas", {"crear_reserva": [1]})
    assert isinstance(env, ReservasEnv)
    first, err1 = run(env, "crear_reserva", nombre="Ana", fecha="2026-12-12", hora="20:00", personas=4)
    second, err2 = run(env, "crear_reserva", nombre="Ana", fecha="2026-12-12", hora="20:00", personas=4)
    assert err1
    assert "temporalmente" in str(first["error"])
    assert not err2
    assert second["id"] == "R-0001"


def test_validation_and_unknown_tool() -> None:
    env = ReservasEnv()
    data, err = run(env, "crear_reserva", nombre="Ana", fecha="2026-12-12", hora="20:30", personas="4")
    assert err
    assert "personas" in str(data["error"])
    assert "hora" in str(data["error"])
    data, err = run(env, "borrar_todo")
    assert err
    assert "desconocida" in str(data["error"])
    data, err = run(env, "buscar_disponibilidad", fecha="12/12/2026", personas=2)
    assert err
    assert "AAAA-MM-DD" in str(data["error"])


def test_validate_arguments_rejects_bool_as_integer_and_extras() -> None:
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}},
        "required": ["n"],
        "additionalProperties": False,
    }
    assert validate_arguments(schema, {"n": 3}) == []
    assert validate_arguments(schema, {"n": True}) == ["'n' debe ser integer"]
    assert validate_arguments(schema, {}) == ["falta el argumento requerido 'n'"]
    assert validate_arguments(schema, {"n": 1, "x": 2}) == ["argumento no permitido 'x'"]


def test_parse_error_never_executes() -> None:
    env = ReservasEnv()
    call = ToolCall("c", "crear_reserva", {}, parse_error="argumentos no son JSON válido")
    result = execute_tool({t.spec.name: t for t in env.tools()}, call)
    assert result.is_error
    assert env.state()["llamadas"] == {}

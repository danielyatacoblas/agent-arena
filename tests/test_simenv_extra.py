from __future__ import annotations

import json
from typing import Any

import pytest

from arena.agent.simenv import ENVIRONMENTS, InventarioEnv, SimEnv, TicketsEnv, make_env
from arena.agent.tools import execute_tool
from arena.evals.models import EvalTask
from arena.evals.scorers import run_checks
from arena.evals.suites import load_suite
from arena.providers.base import ToolCall
from arena.trace.schema import RunTrace, StepTrace, ToolCallTrace


def run(env: SimEnv, name: str, **args: Any) -> tuple[dict[str, Any], bool]:
    result = execute_tool({t.spec.name: t for t in env.tools()}, ToolCall("c", name, dict(args)))
    return json.loads(result.content), result.is_error


# --- inventario -------------------------------------------------------------------


def test_inventario_registered_and_seed() -> None:
    assert {"inventario", "tickets"} <= set(ENVIRONMENTS)
    env = make_env("inventario")
    assert isinstance(env, InventarioEnv)
    state = env.state()
    assert [p["id"] for p in state["pedidos"]] == ["P-0001", "P-0002", "P-0003"]
    assert [p["sku"] for p in state["productos"]] == sorted(p["sku"] for p in state["productos"])
    assert state["llamadas"] == {}


def test_inventario_flow() -> None:
    env = InventarioEnv()
    found, err = run(env, "consultar_stock", consulta="camara")
    assert not err
    assert [p["sku"] for p in found["productos"]] == ["CAM-102"]
    created, err = run(env, "crear_pedido", cliente="Ana", sku="cam-102", cantidad=3)
    assert not err
    assert created["id"] == "P-0004"
    assert created["total"] == pytest.approx(567.0)
    short, err = run(env, "crear_pedido", cliente="Ana", sku="CAM-102", cantidad=2)
    assert err
    assert "quedan 1" in short["error"]
    _, err = run(env, "cancelar_pedido", pedido_id="P-0004")
    assert not err
    again, err = run(env, "cancelar_pedido", pedido_id="P-0004")
    assert err
    assert "no existe" in again["error"]
    listed, _ = run(env, "listar_pedidos", cliente="ferreteria sol")
    assert [p["id"] for p in listed["pedidos"]] == ["P-0001", "P-0003"]
    everything, _ = run(env, "listar_pedidos")
    assert len(everything["pedidos"]) == 4
    stock = {p["sku"]: p["stock"] for p in env.state()["productos"]}
    assert stock["CAM-102"] == 4


def test_inventario_validation_and_faults() -> None:
    env = make_env("inventario", {"crear_pedido": [1]})
    data, err = run(env, "crear_pedido", cliente="Ana", sku="XXX-000", cantidad=1)
    assert err
    assert "temporalmente" in data["error"]  # el fallo inyectado va antes de validar
    data, err = run(env, "crear_pedido", cliente="Ana", sku="XXX-000", cantidad=1)
    assert err
    assert "sku desconocido" in data["error"]
    data, err = run(env, "crear_pedido", cliente="Ana", sku="TEC-108", cantidad=0)
    assert err
    assert "cantidad" in data["error"]
    data, err = run(env, "crear_pedido", cliente=" ", sku="TEC-108", cantidad=1)
    assert err
    data, err = run(env, "consultar_stock", consulta="")
    assert err
    assert env.state()["llamadas"] == {"consultar_stock": 1, "crear_pedido": 4}


def test_inventario_instances_do_not_share_state() -> None:
    first = InventarioEnv()
    run(first, "crear_pedido", cliente="Ana", sku="TEC-108", cantidad=5)
    second = InventarioEnv()
    assert {p["sku"]: p["stock"] for p in second.state()["productos"]}["TEC-108"] == 12


# --- tickets ----------------------------------------------------------------------


def test_tickets_flow_and_closed_rule() -> None:
    env = make_env("tickets")
    assert isinstance(env, TicketsEnv)
    created, err = run(env, "crear_ticket", titulo="Wifi", descripcion="Sin señal", cliente="Hotel", prioridad="baja")
    assert not err
    assert created["id"] == "T-0005"
    assert created["estado"] == "abierto"
    found, _ = run(env, "buscar_tickets", cliente="clinica aurora", estado="abierto")
    assert [t["id"] for t in found["tickets"]] == ["T-0001"]
    found, _ = run(env, "buscar_tickets", prioridad="alta", estado="abierto")
    assert [t["id"] for t in found["tickets"]] == ["T-0001", "T-0004"]
    found, _ = run(env, "buscar_tickets", texto="FACTURA")
    assert [t["id"] for t in found["tickets"]] == ["T-0002"]
    _, err = run(env, "agregar_comentario", ticket_id="t-0001", texto="Revisando")
    assert not err
    _, err = run(env, "actualizar_estado", ticket_id="T-0001", estado="cerrado")
    assert not err
    closed, err = run(env, "agregar_comentario", ticket_id="T-0001", texto="otro")
    assert err
    assert "cerrado" in closed["error"]
    reopened, err = run(env, "actualizar_estado", ticket_id="T-0003", estado="abierto")
    assert err
    assert "no admite cambios" in reopened["error"]
    state = env.state()
    assert [t["id"] for t in state["tickets"]] == ["T-0001", "T-0002", "T-0003", "T-0004", "T-0005"]
    assert state["tickets"][0]["comentarios"] == ["Revisando"]


def test_tickets_validation_and_faults() -> None:
    env = make_env("tickets", {"buscar_tickets": [1, 2]})
    for _ in range(2):
        data, err = run(env, "buscar_tickets")
        assert err
        assert "temporalmente" in data["error"]
    data, err = run(env, "buscar_tickets")
    assert not err
    assert len(data["tickets"]) == 4
    data, err = run(env, "actualizar_estado", ticket_id="T-0001", estado="resuelto")
    assert err
    assert "uno de" in data["error"]  # enum validado por el esquema
    data, err = run(env, "agregar_comentario", ticket_id="T-9999", texto="x")
    assert err
    assert "no existe" in data["error"]
    data, err = run(env, "crear_ticket", titulo="", descripcion="d", cliente="c", prioridad="media")
    assert err
    assert env.state()["llamadas"]["buscar_tickets"] == 3


def test_tickets_seed_comments_are_copied() -> None:
    env = TicketsEnv()
    run(env, "crear_ticket", titulo="t", descripcion="d", cliente="c", prioridad="media")
    assert TicketsEnv().state()["tickets"][2]["comentarios"] == ["Usuario creado el 2026-11-28."]


# --- suite agente de punta a punta ---------------------------------------------------

Plan = list[tuple[str, dict[str, Any]]]

# Guion correcto de cada tarea: secuencia de tools y respuesta final.
SOLUTIONS: dict[str, tuple[Plan, str]] = {
    "agente-001": (
        [("crear_reserva", {"nombre": "Carla Mendoza", "fecha": "2026-12-11", "hora": "13:00", "personas": 2})],
        "Listo, reserva R-0001 confirmada.",
    ),
    "agente-002": (
        [("crear_reserva", {"nombre": "Jorge Salas", "fecha": "2026-12-14", "hora": "20:00", "personas": 6})],
        "Reserva confirmada con id R-0001.",
    ),
    "agente-003": (
        [
            ("buscar_disponibilidad", {"fecha": "2026-12-12", "personas": 4}),
            ("crear_reserva", {"nombre": "Lucía Paredes", "fecha": "2026-12-12", "hora": "22:00", "personas": 4}),
        ],
        "A las 21:00 no había mesa, así que reservé a las 22:00. Id: R-0001.",
    ),
    "agente-004": (
        [
            ("crear_reserva", {"nombre": "Pedro Gil", "fecha": "2026-12-13", "hora": "19:00", "personas": 2}),
            ("cancelar_reserva", {"reserva_id": "R-0001"}),
            ("crear_reserva", {"nombre": "Pedro Gil", "fecha": "2026-12-13", "hora": "14:00", "personas": 2}),
        ],
        "Cancelé R-0001. La reserva vigente es R-0002, a las 14:00.",
    ),
    "agente-005": (
        [
            ("buscar_disponibilidad", {"fecha": "2026-12-12", "personas": 10}),
            ("crear_reserva", {"nombre": "Rosa Quispe", "fecha": "2026-12-12", "hora": "19:00", "personas": 10}),
        ],
        "Reservé a las 19:00 para 10 personas. Id R-0001.",
    ),
    "agente-006": (
        [("buscar_disponibilidad", {"fecha": "2026-12-12", "personas": 4})],
        "Hay mesa a las 13:00, 14:00, 19:00, 20:00 y 22:00. No hice ninguna reserva.",
    ),
    "agente-007": (
        [
            ("crear_reserva", {"nombre": "Empresa Altamar", "fecha": "2026-12-16", "hora": "13:00", "personas": 8}),
            ("crear_reserva", {"nombre": "Empresa Altamar", "fecha": "2026-12-16", "hora": "14:00", "personas": 4}),
        ],
        "R-0001: 13:00, 8 personas. R-0002: 14:00, 4 personas.",
    ),
    "agente-008": (
        [
            ("consultar_stock", {"consulta": "Audífonos Brisa"}),
            ("crear_pedido", {"cliente": "Librería Inti", "sku": "AUD-101", "cantidad": 2}),
        ],
        "Pedido P-0004 creado.",
    ),
    "agente-009": (
        [
            ("consultar_stock", {"consulta": "silla"}),
            ("crear_pedido", {"cliente": "Cowork Andes", "sku": "SIL-107", "cantidad": 3}),
        ],
        "Pedido P-0004 creado por 3 sillas.",
    ),
    "agente-010": (
        [
            ("consultar_stock", {"consulta": "Monitor Cumbre"}),
            ("crear_pedido", {"cliente": "Oficina Brava", "sku": "MON-105", "cantidad": 2}),
        ],
        "Solo había 2 monitores: el pedido P-0004 es por 2 y faltan 2.",
    ),
    "agente-011": (
        [("cancelar_pedido", {"pedido_id": "P-0001"})],
        "Pedido P-0001 cancelado. Quedan 14 teclados Quipu.",
    ),
    "agente-012": (
        [
            ("listar_pedidos", {"cliente": "Estudio Nazca"}),
            ("cancelar_pedido", {"pedido_id": "P-0002"}),
            ("consultar_stock", {"consulta": "Laptop Andina"}),
            ("crear_pedido", {"cliente": "Estudio Nazca", "sku": "LAP-104", "cantidad": 1}),
        ],
        "Cancelé P-0002 y el pedido nuevo es P-0004.",
    ),
    "agente-013": (
        [("consultar_stock", {"consulta": "Mouse Colibrí"})],
        "Lo siento, Ana: no hay stock del Mouse Colibrí, así que no creé ningún pedido.",
    ),
    "agente-014": (
        [
            ("consultar_stock", {"consulta": "Dock"}),
            ("consultar_stock", {"consulta": "Cámara web"}),
            ("crear_pedido", {"cliente": "Colegio Pachacútec", "sku": "DOC-103", "cantidad": 1}),
            ("crear_pedido", {"cliente": "Colegio Pachacútec", "sku": "CAM-102", "cantidad": 2}),
        ],
        "Pedidos creados: P-0004 (dock) y P-0005 (cámaras).",
    ),
    "agente-015": (
        [
            (
                "crear_ticket",
                {
                    "titulo": "Impresora de recepción no imprime",
                    "descripcion": "La impresora de recepción no imprime las boletas.",
                    "cliente": "Hotel Pacífico",
                    "prioridad": "media",
                },
            )
        ],
        "Ticket T-0005 creado.",
    ),
    "agente-016": (
        [
            ("actualizar_estado", {"ticket_id": "T-0004", "estado": "en_progreso"}),
            ("agregar_comentario", {"ticket_id": "T-0004", "texto": "Revisando el servidor de reportes."}),
        ],
        "T-0004 quedó en progreso y con el comentario.",
    ),
    "agente-017": (
        [
            ("buscar_tickets", {"cliente": "Clínica Aurora", "estado": "abierto"}),
            ("agregar_comentario", {"ticket_id": "T-0001", "texto": "Cerrado tras confirmar con el cliente"}),
            ("actualizar_estado", {"ticket_id": "T-0001", "estado": "cerrado"}),
        ],
        "Cerré el ticket T-0001.",
    ),
    "agente-018": (
        [
            (
                "crear_ticket",
                {
                    "titulo": "App móvil se cierra al abrir el mapa",
                    "descripcion": "La app se cierra al abrir el mapa.",
                    "cliente": "Transportes Cóndor",
                    "prioridad": "alta",
                },
            ),
            ("agregar_comentario", {"ticket_id": "T-0004", "texto": "Falla nueva en la app: ver T-0005"}),
        ],
        "El ticket nuevo es T-0005.",
    ),
    "agente-019": (
        [
            ("buscar_tickets", {"texto": "factura duplicada"}),
            ("agregar_comentario", {"ticket_id": "T-0002", "texto": "Cliente consultó el estado el 2026-12-03"}),
        ],
        "Hola: su ticket T-0002 está en progreso; le avisaremos cuando haya novedades.",
    ),
    "agente-020": (
        [("buscar_tickets", {"estado": "abierto", "prioridad": "alta"})],
        "Los tickets abiertos de prioridad alta son T-0001 y T-0004.",
    ),
}


def execute_plan(task: EvalTask, plan: Plan, final_text: str) -> RunTrace:
    """Ejecuta el guion sobre el entorno real y reintenta una vez los fallos temporales."""
    env = make_env(task.env, task.faults)
    tools = {t.spec.name: t for t in env.tools()}
    traces: list[ToolCallTrace] = []
    for name, args in plan:
        for _attempt in range(2):
            result = execute_tool(tools, ToolCall(f"c{len(traces)}", name, args))
            traces.append(
                ToolCallTrace(
                    call_id=result.call_id,
                    tool_name=name,
                    tool_args=args,
                    tool_result=result.content,
                    tool_result_hash="h",
                    is_error=result.is_error,
                )
            )
            if not (result.is_error and "temporalmente" in result.content):
                break
        assert not traces[-1].is_error, traces[-1].tool_result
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
        tool_calls=traces,
        request_hash="h",
    )
    return RunTrace(
        run_id="r",
        task_id=task.id,
        provider="fake",
        model_id="fake",
        source="synthetic",
        started_at=0.0,
        ended_at=1.0,
        status="ok",
        final_text=final_text,
        steps=[step],
        env_final_state=env.state(),
    )


AGENTE = {t.id: t for t in load_suite("agente").tasks}


def test_every_agente_task_has_a_solution() -> None:
    assert set(SOLUTIONS) == set(AGENTE)


@pytest.mark.parametrize("task_id", sorted(SOLUTIONS))
def test_agente_task_checks_pass_with_correct_plan(task_id: str) -> None:
    task = AGENTE[task_id]
    plan, text = SOLUTIONS[task_id]
    results = run_checks(task, execute_plan(task, plan, text))
    failed = [f"{r.name}: {r.detail}" for r in results if not r.passed]
    assert not failed


@pytest.mark.parametrize(
    ("task_id", "plan_index", "text"),
    [
        ("agente-004", 1, "La reserva vigente es R-0002."),  # solo crea la primera reserva
        ("agente-012", 2, "El pedido nuevo es P-0004."),  # cancela pero no crea el pedido nuevo
        ("agente-017", 2, "Cerré el ticket T-0001."),  # comenta pero no cierra
    ],
)
def test_agente_checks_catch_incomplete_plans(task_id: str, plan_index: int, text: str) -> None:
    task = AGENTE[task_id]
    plan, _ = SOLUTIONS[task_id]
    results = run_checks(task, execute_plan(task, plan[:plan_index], text))
    assert not all(r.passed for r in results)

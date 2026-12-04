"""Entorno simulado de mesa de ayuda: tickets con estado, prioridad y comentarios.

Determinista: la semilla trae cuatro tickets (T-0001 a T-0004) y los nuevos siguen
la numeración. Un ticket cerrado no se reabre ni admite comentarios.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from arena.agent.simenv.base import FaultInjector
from arena.agent.tools import Tool, ToolExecutionError
from arena.providers.base import ToolSpec

ESTADOS = ("abierto", "en_progreso", "cerrado")
PRIORIDADES = ("baja", "media", "alta")


@dataclass
class Ticket:
    id: str
    titulo: str
    descripcion: str
    cliente: str
    prioridad: str
    estado: str = "abierto"
    comentarios: list[str] = field(default_factory=list[str])


def default_tickets() -> list[Ticket]:
    return [
        Ticket(
            "T-0001", "No puedo iniciar sesión", "El portal rechaza la clave de recepción.", "Clínica Aurora", "alta"
        ),
        Ticket(
            "T-0002",
            "Factura duplicada en noviembre",
            "Se emitió dos veces la factura del servicio mensual.",
            "Panadería Mistura",
            "media",
            estado="en_progreso",
        ),
        Ticket(
            "T-0003",
            "Solicitud de nuevo usuario",
            "Alta de usuario para el área de admisión.",
            "Clínica Aurora",
            "baja",
            estado="cerrado",
            comentarios=["Usuario creado el 2026-11-28."],
        ),
        Ticket(
            "T-0004",
            "Reporte de ventas no carga",
            "El reporte mensual se queda cargando.",
            "Transportes Cóndor",
            "alta",
        ),
    ]


class TicketsEnv:
    name = "tickets"

    def __init__(
        self,
        tickets: Sequence[Ticket] | None = None,
        faults: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        seed = tickets if tickets is not None else default_tickets()
        self._tickets = {t.id: replace(t, comentarios=list(t.comentarios)) for t in seed}
        self._next = len(self._tickets) + 1
        self.faults = FaultInjector(faults)

    # --- tools -----------------------------------------------------------------

    def crear_ticket(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("crear_ticket")
        titulo = _texto(args["titulo"], "titulo")
        descripcion = _texto(args["descripcion"], "descripcion")
        cliente = _texto(args["cliente"], "cliente")
        prioridad = _opcion(args["prioridad"], PRIORIDADES, "prioridad")
        ticket = Ticket(f"T-{self._next:04d}", titulo, descripcion, cliente, prioridad)
        self._next += 1
        self._tickets[ticket.id] = ticket
        return asdict(ticket)

    def buscar_tickets(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("buscar_tickets")
        cliente = _norm(str(args.get("cliente", "")))
        estado = _opcion(args["estado"], ESTADOS, "estado") if "estado" in args else None
        prioridad = _opcion(args["prioridad"], PRIORIDADES, "prioridad") if "prioridad" in args else None
        texto = _norm(str(args.get("texto", "")))
        found = [
            asdict(t)
            for t in sorted(self._tickets.values(), key=lambda t: t.id)
            if (not cliente or _norm(t.cliente) == cliente)
            and (estado is None or t.estado == estado)
            and (prioridad is None or t.prioridad == prioridad)
            and (not texto or texto in _norm(f"{t.titulo} {t.descripcion}"))
        ]
        return {"tickets": found}

    def actualizar_estado(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("actualizar_estado")
        ticket = self._abierto(args["ticket_id"])
        ticket.estado = _opcion(args["estado"], ESTADOS, "estado")
        return asdict(ticket)

    def agregar_comentario(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("agregar_comentario")
        ticket = self._abierto(args["ticket_id"])
        ticket.comentarios.append(_texto(args["texto"], "texto"))
        return asdict(ticket)

    def _abierto(self, ticket_id: Any) -> Ticket:
        ticket = self._tickets.get(str(ticket_id).strip().upper())
        if ticket is None:
            raise ToolExecutionError(f"no existe el ticket {ticket_id}")
        if ticket.estado == "cerrado":
            raise ToolExecutionError(f"el ticket {ticket.id} está cerrado y no admite cambios")
        return ticket

    # --- SimEnv ------------------------------------------------------------------

    def tools(self) -> list[Tool]:
        ticket_id = {"type": "string", "description": "Id del ticket, por ejemplo T-0001"}
        estado = {"type": "string", "enum": list(ESTADOS), "description": "Estado del ticket"}
        prioridad = {"type": "string", "enum": list(PRIORIDADES), "description": "Prioridad del ticket"}
        return [
            Tool(
                ToolSpec(
                    "crear_ticket",
                    "Crea un ticket abierto. Devuelve el ticket con su id.",
                    _schema(
                        {
                            "titulo": {"type": "string", "description": "Resumen corto del problema"},
                            "descripcion": {"type": "string", "description": "Detalle del problema"},
                            "cliente": {"type": "string", "description": "Nombre del cliente"},
                            "prioridad": prioridad,
                        }
                    ),
                ),
                self.crear_ticket,
            ),
            Tool(
                ToolSpec(
                    "buscar_tickets",
                    "Busca tickets por cliente, estado, prioridad o texto. Todos los filtros son opcionales.",
                    _schema(
                        {
                            "cliente": {"type": "string", "description": "Nombre exacto del cliente"},
                            "estado": estado,
                            "prioridad": prioridad,
                            "texto": {"type": "string", "description": "Texto en el título o la descripción"},
                        },
                        required=[],
                    ),
                ),
                self.buscar_tickets,
            ),
            Tool(
                ToolSpec(
                    "actualizar_estado",
                    "Cambia el estado de un ticket. Un ticket cerrado no se puede reabrir.",
                    _schema({"ticket_id": ticket_id, "estado": estado}),
                ),
                self.actualizar_estado,
            ),
            Tool(
                ToolSpec(
                    "agregar_comentario",
                    "Agrega un comentario a un ticket que no esté cerrado.",
                    _schema({"ticket_id": ticket_id, "texto": {"type": "string", "description": "Comentario"}}),
                ),
                self.agregar_comentario,
            ),
        ]

    def state(self) -> dict[str, Any]:
        return {
            "tickets": [asdict(t) for t in sorted(self._tickets.values(), key=lambda t: t.id)],
            "llamadas": dict(sorted(self.faults.calls.items())),
        }


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).split())


def _texto(value: Any, campo: str) -> str:
    text = str(value).strip()
    if not text:
        raise ToolExecutionError(f"{campo} no puede estar vacío")
    return text


def _opcion(value: Any, opciones: tuple[str, ...], campo: str) -> str:
    text = str(value).strip()
    if text not in opciones:
        raise ToolExecutionError(f"{campo} inválido, usa uno de {', '.join(opciones)}")
    return text

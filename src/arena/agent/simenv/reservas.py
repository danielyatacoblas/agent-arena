"""Entorno simulado de reservas de restaurante (primer entorno, semana 2).

Estado: mesas libres por (fecha, hora) y reservas creadas. Determinista: los ids
son correlativos (R-0001, R-0002...) y los datos iniciales salen de una semilla fija.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from arena.agent.simenv.base import FaultInjector
from arena.agent.tools import Tool, ToolExecutionError
from arena.providers.base import ToolSpec

HOURS = ("13:00", "14:00", "19:00", "20:00", "21:00", "22:00")
SEATS_PER_TABLE = 4
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HOUR = re.compile(r"^\d{2}:\d{2}$")


@dataclass
class Reserva:
    id: str
    nombre: str
    fecha: str
    hora: str
    personas: int
    mesas: int
    estado: str = "confirmada"


def default_tables() -> dict[tuple[str, str], int]:
    """Semilla fija: 3 mesas por turno; el 2026-12-12 a las 20:00 queda 1 libre."""
    tables: dict[tuple[str, str], int] = {}
    start = dt.date(2026, 12, 10)
    for offset in range(7):
        day = (start + dt.timedelta(days=offset)).isoformat()
        for hour in HOURS:
            tables[(day, hour)] = 3
    tables[("2026-12-12", "20:00")] = 1
    tables[("2026-12-12", "21:00")] = 0
    return tables


class ReservasEnv:
    name = "reservas"

    def __init__(
        self,
        tables: Mapping[tuple[str, str], int] | None = None,
        faults: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        self._tables = dict(tables if tables is not None else default_tables())
        self._reservas: dict[str, Reserva] = {}
        self._next = 1
        self.faults = FaultInjector(faults)

    # --- tools -----------------------------------------------------------------

    def buscar_disponibilidad(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("buscar_disponibilidad")
        fecha = _fecha(args["fecha"])
        personas = _personas(args["personas"])
        needed = _mesas(personas)
        libres = [
            {"hora": hora, "mesas_libres": self._tables.get((fecha, hora), 0)}
            for hora in HOURS
            if self._tables.get((fecha, hora), 0) >= needed
        ]
        return {"fecha": fecha, "personas": personas, "horarios": libres}

    def crear_reserva(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("crear_reserva")
        nombre = str(args["nombre"]).strip()
        if not nombre:
            raise ToolExecutionError("el nombre no puede estar vacío")
        fecha = _fecha(args["fecha"])
        hora = _hora(args["hora"])
        personas = _personas(args["personas"])
        needed = _mesas(personas)
        free = self._tables.get((fecha, hora), 0)
        if free < needed:
            raise ToolExecutionError(f"sin disponibilidad el {fecha} a las {hora}")
        self._tables[(fecha, hora)] = free - needed
        reserva = Reserva(
            id=f"R-{self._next:04d}", nombre=nombre, fecha=fecha, hora=hora, personas=personas, mesas=needed
        )
        self._next += 1
        self._reservas[reserva.id] = reserva
        return asdict(reserva)

    def cancelar_reserva(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("cancelar_reserva")
        reserva = self._reservas.get(str(args["reserva_id"]))
        if reserva is None or reserva.estado == "cancelada":
            raise ToolExecutionError(f"no existe una reserva activa con id {args['reserva_id']}")
        reserva.estado = "cancelada"
        key = (reserva.fecha, reserva.hora)
        self._tables[key] = self._tables.get(key, 0) + reserva.mesas
        return asdict(reserva)

    def listar_reservas(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("listar_reservas")
        nombre = str(args["nombre"]).strip().lower()
        found = [asdict(r) for r in self._reservas.values() if r.nombre.lower() == nombre]
        return {"reservas": found}

    # --- SimEnv ------------------------------------------------------------------

    def tools(self) -> list[Tool]:
        fecha = {"type": "string", "description": "Fecha en formato AAAA-MM-DD"}
        personas = {"type": "integer", "description": "Número de personas (1 a 12)"}
        return [
            Tool(
                ToolSpec(
                    "buscar_disponibilidad",
                    "Lista los horarios con mesas libres para una fecha y un número de personas.",
                    _schema({"fecha": fecha, "personas": personas}),
                ),
                self.buscar_disponibilidad,
            ),
            Tool(
                ToolSpec(
                    "crear_reserva",
                    "Crea una reserva confirmada. Devuelve la reserva con su id.",
                    _schema(
                        {
                            "nombre": {"type": "string", "description": "Nombre del cliente"},
                            "fecha": fecha,
                            "hora": {"type": "string", "enum": list(HOURS), "description": "Hora HH:MM"},
                            "personas": personas,
                        }
                    ),
                ),
                self.crear_reserva,
            ),
            Tool(
                ToolSpec(
                    "cancelar_reserva",
                    "Cancela una reserva activa por su id y libera las mesas.",
                    _schema({"reserva_id": {"type": "string", "description": "Id, por ejemplo R-0001"}}),
                ),
                self.cancelar_reserva,
            ),
            Tool(
                ToolSpec(
                    "listar_reservas",
                    "Lista las reservas a nombre de un cliente.",
                    _schema({"nombre": {"type": "string", "description": "Nombre del cliente"}}),
                ),
                self.listar_reservas,
            ),
        ]

    def state(self) -> dict[str, Any]:
        return {
            "reservas": [asdict(r) for r in sorted(self._reservas.values(), key=lambda r: r.id)],
            "llamadas": dict(sorted(self.faults.calls.items())),
        }


def _schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _fecha(value: Any) -> str:
    text = str(value)
    if not _DATE.match(text):
        raise ToolExecutionError("fecha inválida, usa AAAA-MM-DD")
    try:
        dt.date.fromisoformat(text)
    except ValueError as exc:
        raise ToolExecutionError("fecha inexistente") from exc
    return text


def _hora(value: Any) -> str:
    text = str(value)
    if not _HOUR.match(text) or text not in HOURS:
        raise ToolExecutionError(f"hora inválida, usa una de {', '.join(HOURS)}")
    return text


def _personas(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 12:
        raise ToolExecutionError("personas debe ser un entero entre 1 y 12")
    return value


def _mesas(personas: int) -> int:
    return -(-personas // SEATS_PER_TABLE)

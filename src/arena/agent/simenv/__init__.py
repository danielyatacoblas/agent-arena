"""Entornos simulados con estado."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from arena.agent.simenv.base import FaultInjector, NullEnv, SimEnv
from arena.agent.simenv.inventario import InventarioEnv
from arena.agent.simenv.reservas import ReservasEnv
from arena.agent.simenv.tickets import TicketsEnv

EnvFactory = Callable[[Mapping[str, Sequence[int]] | None], SimEnv]

ENVIRONMENTS: dict[str, EnvFactory] = {
    "none": lambda _faults: NullEnv(),
    "reservas": lambda faults: ReservasEnv(faults=faults),
    "inventario": lambda faults: InventarioEnv(faults=faults),
    "tickets": lambda faults: TicketsEnv(faults=faults),
}


def make_env(name: str, faults: Mapping[str, Sequence[int]] | None = None) -> SimEnv:
    try:
        factory = ENVIRONMENTS[name]
    except KeyError as exc:
        raise ValueError(f"entorno desconocido: {name}. Disponibles: {', '.join(ENVIRONMENTS)}") from exc
    return factory(faults)


__all__ = [
    "ENVIRONMENTS",
    "FaultInjector",
    "InventarioEnv",
    "NullEnv",
    "ReservasEnv",
    "SimEnv",
    "TicketsEnv",
    "make_env",
]

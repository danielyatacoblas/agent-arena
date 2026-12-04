"""Entorno simulado de inventario y pedidos de una tienda de tecnología.

Estado: productos con stock y pedidos. Determinista: la semilla trae tres pedidos
(P-0001 a P-0003) y los nuevos siguen la numeración (P-0004, P-0005...).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from arena.agent.simenv.base import FaultInjector
from arena.agent.tools import Tool, ToolExecutionError
from arena.providers.base import ToolSpec

MAX_CANTIDAD = 50


@dataclass
class Producto:
    sku: str
    nombre: str
    stock: int
    precio: float


@dataclass
class Pedido:
    id: str
    cliente: str
    sku: str
    cantidad: int
    total: float
    estado: str = "confirmado"


def default_productos() -> list[Producto]:
    """Semilla fija. El stock ya descuenta los pedidos confirmados de la semilla."""
    return [
        Producto("AUD-101", "Audífonos Brisa", 7, 149.9),
        Producto("CAM-102", "Cámara web Lucero", 4, 189.0),
        Producto("DOC-103", "Dock USB-C Ruta", 1, 259.0),
        Producto("LAP-104", "Laptop Andina 14", 5, 3299.0),
        Producto("MON-105", "Monitor Cumbre 27", 2, 1150.0),
        Producto("RAT-106", "Mouse Colibrí", 0, 59.9),
        Producto("SIL-107", "Silla ergonómica Puna", 3, 899.0),
        Producto("TEC-108", "Teclado Quipu", 12, 129.0),
    ]


def default_pedidos() -> list[Pedido]:
    return [
        Pedido("P-0001", "Ferretería Sol", "TEC-108", 2, 258.0),
        Pedido("P-0002", "Estudio Nazca", "MON-105", 1, 1150.0),
        Pedido("P-0003", "Ferretería Sol", "AUD-101", 3, 449.7, estado="cancelado"),
    ]


class InventarioEnv:
    name = "inventario"

    def __init__(
        self,
        productos: Sequence[Producto] | None = None,
        pedidos: Sequence[Pedido] | None = None,
        faults: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        seed_productos = productos if productos is not None else default_productos()
        seed_pedidos = pedidos if pedidos is not None else default_pedidos()
        self._productos = {p.sku: Producto(**asdict(p)) for p in seed_productos}
        self._pedidos = {p.id: Pedido(**asdict(p)) for p in seed_pedidos}
        self._next = len(self._pedidos) + 1
        self.faults = FaultInjector(faults)

    # --- tools -----------------------------------------------------------------

    def consultar_stock(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("consultar_stock")
        consulta = _norm(str(args["consulta"]))
        if not consulta:
            raise ToolExecutionError("la consulta no puede estar vacía")
        found = [
            asdict(p)
            for p in sorted(self._productos.values(), key=lambda p: p.sku)
            if _norm(p.sku) == consulta or consulta in _norm(p.nombre)
        ]
        return {"consulta": args["consulta"], "productos": found}

    def crear_pedido(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("crear_pedido")
        cliente = str(args["cliente"]).strip()
        if not cliente:
            raise ToolExecutionError("el cliente no puede estar vacío")
        producto = self._producto(args["sku"])
        cantidad = _cantidad(args["cantidad"])
        if producto.stock < cantidad:
            raise ToolExecutionError(f"stock insuficiente de {producto.sku}: quedan {producto.stock}")
        producto.stock -= cantidad
        pedido = Pedido(
            id=f"P-{self._next:04d}",
            cliente=cliente,
            sku=producto.sku,
            cantidad=cantidad,
            total=round(producto.precio * cantidad, 2),
        )
        self._next += 1
        self._pedidos[pedido.id] = pedido
        return asdict(pedido)

    def cancelar_pedido(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("cancelar_pedido")
        pedido = self._pedidos.get(str(args["pedido_id"]).strip())
        if pedido is None or pedido.estado != "confirmado":
            raise ToolExecutionError(f"no existe un pedido confirmado con id {args['pedido_id']}")
        pedido.estado = "cancelado"
        self._productos[pedido.sku].stock += pedido.cantidad
        return asdict(pedido)

    def listar_pedidos(self, args: dict[str, Any]) -> dict[str, Any]:
        self.faults.check("listar_pedidos")
        cliente = _norm(str(args.get("cliente", "")))
        found = [
            asdict(p)
            for p in sorted(self._pedidos.values(), key=lambda p: p.id)
            if not cliente or _norm(p.cliente) == cliente
        ]
        return {"pedidos": found}

    def _producto(self, sku: Any) -> Producto:
        producto = self._productos.get(str(sku).strip().upper())
        if producto is None:
            raise ToolExecutionError(f"sku desconocido: {sku}. Usa consultar_stock para encontrarlo")
        return producto

    # --- SimEnv ------------------------------------------------------------------

    def tools(self) -> list[Tool]:
        sku = {"type": "string", "description": "Código del producto, por ejemplo TEC-108"}
        return [
            Tool(
                ToolSpec(
                    "consultar_stock",
                    "Busca productos por sku exacto o por parte del nombre y devuelve stock y precio.",
                    _schema({"consulta": {"type": "string", "description": "Sku o parte del nombre"}}),
                ),
                self.consultar_stock,
            ),
            Tool(
                ToolSpec(
                    "crear_pedido",
                    "Crea un pedido confirmado y descuenta el stock. Devuelve el pedido con su id.",
                    _schema(
                        {
                            "cliente": {"type": "string", "description": "Nombre del cliente"},
                            "sku": sku,
                            "cantidad": {"type": "integer", "description": f"Unidades (1 a {MAX_CANTIDAD})"},
                        }
                    ),
                ),
                self.crear_pedido,
            ),
            Tool(
                ToolSpec(
                    "cancelar_pedido",
                    "Cancela un pedido confirmado por su id y devuelve las unidades al stock.",
                    _schema({"pedido_id": {"type": "string", "description": "Id, por ejemplo P-0001"}}),
                ),
                self.cancelar_pedido,
            ),
            Tool(
                ToolSpec(
                    "listar_pedidos",
                    "Lista los pedidos de un cliente. Sin cliente, lista todos.",
                    _schema({"cliente": {"type": "string", "description": "Nombre del cliente"}}, required=[]),
                ),
                self.listar_pedidos,
            ),
        ]

    def state(self) -> dict[str, Any]:
        return {
            "productos": [asdict(p) for p in sorted(self._productos.values(), key=lambda p: p.sku)],
            "pedidos": [asdict(p) for p in sorted(self._pedidos.values(), key=lambda p: p.id)],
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


def _cantidad(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_CANTIDAD:
        raise ToolExecutionError(f"cantidad debe ser un entero entre 1 y {MAX_CANTIDAD}")
    return value

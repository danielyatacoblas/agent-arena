"""Esquema de trazas: un ``StepTrace`` por llamada al modelo, un ``RunTrace`` por corrida.

Decisión: una llamada puede devolver varias tool calls en paralelo, así que
``tool_name``/``tool_args``/``tool_result_hash`` del plan viven en ``tool_calls``
(una entrada por llamada) en vez de un solo campo por paso.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

SCHEMA_VERSION = 1

RunStatus = Literal["ok", "max_steps", "truncated", "refused", "content_filter", "error"]


class ToolCallTrace(BaseModel):
    call_id: str
    tool_name: str
    tool_args: dict[str, Any]
    tool_result: str = Field(default="", description="Resultado JSON de la tool simulada (datos sintéticos)")
    tool_result_hash: str
    is_error: bool = False
    parse_error: str | None = None


class StepTrace(BaseModel):
    run_id: str
    step: int
    provider: str
    model_id: str
    source: str = Field(description='"ollama:<modelo>", "synthetic" o "live:<proveedor>:<modelo>"')
    replayed: bool = Field(default=False, description="True si salió de un cassette")
    t_start: float
    t_first_token: float | None
    t_end: float
    tokens_in: int = Field(description="Entrada sin caché")
    cache_read: int
    cache_write: int
    tokens_out: int = Field(description="Salida facturada, razonamiento incluido")
    tokens_reasoning: int | None = Field(description="Parte de tokens_out; None si no se separa")
    usage_reported: bool = True
    cost_usd: float | None = Field(description="Se fija al cerrar el paso")
    price_verified: bool
    finish_reason: str
    raw_finish_reason: str | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list[ToolCallTrace])
    request_hash: str
    text: str = ""
    error: str | None = None

    @computed_field
    @property
    def ttft_ms(self) -> float | None:
        if self.t_first_token is None:
            return None
        return round((self.t_first_token - self.t_start) * 1000, 3)

    @computed_field
    @property
    def latency_ms(self) -> float:
        return round((self.t_end - self.t_start) * 1000, 3)


class RunTrace(BaseModel):
    schema_version: int = SCHEMA_VERSION
    run_id: str
    task_id: str
    provider: str
    model_id: str
    source: str
    started_at: float
    ended_at: float
    status: RunStatus
    final_text: str = ""
    error: str | None = None
    steps: list[StepTrace] = Field(default_factory=list[StepTrace])
    env_final_state: dict[str, Any] = Field(default_factory=dict[str, Any])
    playbook: list[str] = Field(default_factory=list[str])

    @computed_field
    @property
    def replayed(self) -> bool:
        return bool(self.steps) and all(s.replayed for s in self.steps)

    @computed_field
    @property
    def cost_usd(self) -> float | None:
        costs = [s.cost_usd for s in self.steps]
        if any(c is None for c in costs):
            return None
        return round(sum(c for c in costs if c is not None), 10)

    @computed_field
    @property
    def price_verified(self) -> bool:
        return all(s.price_verified for s in self.steps)

    @computed_field
    @property
    def tokens(self) -> dict[str, int]:
        return {
            "in": sum(s.tokens_in for s in self.steps),
            "cache_read": sum(s.cache_read for s in self.steps),
            "cache_write": sum(s.cache_write for s in self.steps),
            "out": sum(s.tokens_out for s in self.steps),
            "reasoning": sum(s.tokens_reasoning or 0 for s in self.steps),
        }

    @computed_field
    @property
    def latency_ms(self) -> float:
        return round((self.ended_at - self.started_at) * 1000, 3)

    @computed_field
    @property
    def first_ttft_ms(self) -> float | None:
        return self.steps[0].ttft_ms if self.steps else None

    @computed_field
    @property
    def tool_call_count(self) -> int:
        return sum(len(s.tool_calls) for s in self.steps)

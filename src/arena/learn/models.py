"""Contratos del bucle de aprendizaje estilo ACE (inspirado en arxiv 2510.04618, no una reproducción)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_RULE_CHARS = 200
MAX_PLAYBOOK_RULES = 20

RuleStatus = Literal["proposed", "approved", "rejected", "retired"]


class FeedbackMark(BaseModel):
    """Marca sobre una corrida. ``source="checks"`` = generada por checks deterministas fallidos."""

    run_id: str
    task_id: str
    model_id: str
    verdict: Literal["good", "bad"]
    note: str = ""
    expected: str | None = None
    source: Literal["human", "checks"]
    created_at: str


class Rule(BaseModel):
    id: str
    text: str = Field(max_length=MAX_RULE_CHARS)
    evidence: list[str] = Field(default_factory=list[str])  # run_ids
    status: RuleStatus = "proposed"
    proposed_by: str  # modelo del Reflector
    proposed_source: str | None = None  # source del Reflector (ollama:<m>, synthetic, live:...)
    created_at: str
    approved_by: str | None = None
    helped: int = 0
    harmed: int = 0


class Playbook(BaseModel):
    version: int = 1
    rules: list[Rule] = Field(default_factory=list[Rule])

    def active_texts(self) -> list[str]:
        return [r.text for r in self.rules if r.status == "approved"]


class SplitSummary(BaseModel):
    mean_score: float
    pass_rate: float
    n_tasks: int
    cost_usd: float | None


class AceReport(BaseModel):
    """Antes/después medido SOLO en ``test`` (el Reflector nunca ve ``test``)."""

    model_id: str
    model_source: str
    reflector_model: str
    reflector_source: str
    split: Literal["test"] = "test"
    rules_evaluated: list[Rule]
    rules_status_note: str  # p. ej. "reglas propuestas, sin aprobación humana todavía"
    before: SplitSummary
    after: SplitSummary
    delta_mean: float
    delta_ci: list[float]
    conclusive: bool  # False si el IC cruza 0
    fixed_tasks: list[str]
    broken_tasks: list[str]
    extra_prompt_tokens: int
    extra_cost_usd: float | None
    eval_id_before: str
    eval_id_after: str

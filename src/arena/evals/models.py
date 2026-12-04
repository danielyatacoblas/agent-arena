"""Contratos de evaluación. Los comparten suites, scorers, juez, runner, leaderboard, ACE y demo.

Cambiar un campo aquí es un cambio de contrato: afecta a todos esos módulos.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from arena.agent.tasks import AgentTask

Split = Literal["dev", "test"]
SUITES = ("agente", "extraccion", "rag", "instrucciones")

# Pesos fijos, declarados antes de correr y guardados en el manifiesto. Nunca se
# ajustan después de ver resultados.
DEFAULT_WEIGHTS: dict[str, float] = {"checks": 0.7, "judge": 0.3}
PASS_THRESHOLD = 0.7  # final_score mínimo para contar la tarea como resuelta


class CheckSpec(BaseModel):
    """Un check determinista. ``type`` es la clave en el registro de scorers."""

    model_config = ConfigDict(extra="forbid")

    type: str
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict[str, Any])

    @property
    def label(self) -> str:
        return self.name or self.type


class RetrievalSpec(BaseModel):
    """Recuperación previa (suite RAG): el runner busca y agrega el contexto al prompt."""

    query: str | None = None  # None = usa el prompt de la tarea
    k: int = 3


class EvalTask(AgentTask):
    """Tarea de evaluación: una ``AgentTask`` más checks, rúbrica y verdad esperada."""

    checks: list[CheckSpec] = Field(default_factory=list[CheckSpec])
    rubric: str | None = None  # si existe, la tarea pasa por el juez
    expected: Any = None
    retrieval: RetrievalSpec | None = None
    tags: list[str] = Field(default_factory=list[str])


class Suite(BaseModel):
    name: str
    version_hash: str  # sha256 del contenido canónico de las tareas
    tasks: list[EvalTask]


class CheckResult(BaseModel):
    name: str
    type: str
    passed: bool
    detail: str = ""


class JudgeVerdict(BaseModel):
    judge_model: str
    judge_source: str
    raw_score: int = Field(ge=1, le=5)
    score: float = Field(ge=0.0, le=1.0, description="(raw_score - 1) / 4")
    reason: str
    cost_usd: float | None = None
    error: str | None = None


PairWinner = Literal["a", "b", "tie"]


class PairwiseVerdict(BaseModel):
    """Comparación por pares corrida en orden A/B y B/A. Si cambia con el orden: empate."""

    task_id: str
    model_a: str
    model_b: str
    judge_model: str
    seed: int
    first_order: Literal["ab", "ba"]
    winner_ab: PairWinner  # ganador con A primero (etiquetas originales)
    winner_ba: PairWinner  # ganador con B primero, ya traducido a etiquetas originales
    final: PairWinner
    inconsistent: bool


class TaskScore(BaseModel):
    task_id: str
    suite: str
    split: Split
    model_id: str
    source: str
    run_id: str
    run_status: str
    checks: list[CheckResult] = Field(default_factory=list[CheckResult])
    check_score: float | None = None  # fracción de checks aprobados; None si no hay checks
    judge: JudgeVerdict | None = None
    judge_skipped_reason: str | None = None  # p. ej. "checks fallaron: no se gasta juez"
    final_score: float
    passed: bool
    cost_usd: float | None
    latency_ms: float
    ttft_ms: float | None
    tokens_out: int
    output_chars: int


class EvalManifest(BaseModel):
    """Todo lo necesario para reproducir una corrida de evaluación."""

    eval_id: str
    created_at: str  # ISO-8601 UTC
    arena_version: str
    mode: Literal["live", "ollama", "replay", "fake"]
    suites: dict[str, str]  # suite -> version_hash
    task_ids: list[str]
    models: list[str]
    sources: dict[str, str]  # modelo -> source
    judges: dict[str, str]  # modelo candidato -> modelo juez
    weights: dict[str, float]
    pass_threshold: float
    seed: int
    pricing_checked: str
    playbook: list[str] = Field(default_factory=list[str])
    cassette: str | None = None


class EvalReport(BaseModel):
    manifest: EvalManifest
    scores: list[TaskScore]
    pairwise: list[PairwiseVerdict] = Field(default_factory=list[PairwiseVerdict])


Label = Literal["pass", "fail"]


class HumanLabel(BaseModel):
    """Etiqueta humana a ciegas (sin ver el puntaje del juez)."""

    eval_id: str
    task_id: str
    model_id: str
    run_id: str
    label: Label
    labeler: str
    labeled_at: str
    note: str = ""


class JudgeAgreement(BaseModel):
    """Auditoría del juez. Sin etiquetas humanas, ``status="pending_labels"`` y nada se inventa."""

    status: Literal["ok", "pending_labels"]
    eval_id: str
    judge_models: list[str]
    n_labels: int
    kappa: float | None = None
    kappa_ci: list[float] | None = None
    agreement_rate: float | None = None
    reliable: bool | None = None  # kappa >= 0.6
    positional_inconsistency_rate: float | None = None
    n_pairs: int = 0
    length_correlation: float | None = None  # Spearman puntaje del juez vs caracteres
    self_preference_delta: float | None = None  # puntaje juez mismo proveedor - juez cruzado
    notes: list[str] = Field(default_factory=list[str])

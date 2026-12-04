"""Límites duros de la UI web (plan, sección 11). Todo vive en la app, sin servicios externos.

- Gasto diario persistido en JSON con tope ``ARENA_DAILY_CAP_USD`` (0,25 por defecto): al
  superarlo, el modo live cae a replay. También cae si se supera el tope mensual.
- En live solo se aceptan modelos baratos y ``ollama/*``; ``max_steps`` <= 6 y ``max_tokens`` acotado.
- Prompt de entrada <= 2000 caracteres, límite por IP por minuto y máximo 2 corridas a la vez.
- ``ARENA_KILL=1`` fuerza replay (o sintético si no hay cassette).
- Alertas al 50 % y 90 % de ``ARENA_MONTHLY_CAP_USD`` (5 por defecto).

El reloj es inyectable (``clock`` devuelve segundos epoch) para probar ventanas y días.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from arena.agent.tasks import AgentTask

WebMode = Literal["live", "ollama", "replay", "fake"]
WEB_MODES: tuple[WebMode, ...] = ("fake", "replay", "ollama", "live")

CHEAP_LIVE_MODELS = frozenset({"claude-haiku-5-5", "gemini-3.5-flash-lite", "deepseek-v4.1-flash-maas"})
OLLAMA_PREFIX = "ollama/"

SecondsClock = Callable[[], float]


class LimitError(Exception):
    """Pedido rechazado por un límite. ``status_code`` es el HTTP que corresponde."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class LimitsConfig:
    daily_cap_usd: float = 0.25
    monthly_cap_usd: float = 5.0
    per_ip_per_minute: int = 6
    max_concurrent: int = 2
    max_steps: int = 6
    max_tokens: int = 1024
    max_prompt_chars: int = 2000

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LimitsConfig:
        e = os.environ if env is None else env
        return cls(
            daily_cap_usd=_env_float(e, "ARENA_DAILY_CAP_USD", 0.25),
            monthly_cap_usd=_env_float(e, "ARENA_MONTHLY_CAP_USD", 5.0),
            per_ip_per_minute=_env_int(e, "ARENA_RATE_PER_MINUTE", 6),
            max_concurrent=_env_int(e, "ARENA_MAX_CONCURRENT", 2),
        )


class SpendLedger:
    """Gasto real en USD por día (UTC), persistido en JSON: ``{"days": {"2026-12-03": 0.01}}``."""

    def __init__(self, path: str | Path, clock: SecondsClock = time.time) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()

    def _today(self) -> dt.date:
        return dt.datetime.fromtimestamp(self._clock(), tz=dt.UTC).date()

    def _read(self) -> dict[str, float]:
        if not self.path.exists():
            return {}
        try:
            raw: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Archivo corrupto: no se asume gasto 0 en silencio, se bloquea live hasta revisarlo.
            return {"corrupto": float("inf")}
        days: Any = cast(dict[str, Any], raw).get("days", {}) if isinstance(raw, dict) else {}
        out: dict[str, float] = {}
        if isinstance(days, dict):
            for key, value in cast(dict[Any, Any], days).items():
                if isinstance(key, str) and isinstance(value, int | float):
                    out[key] = float(value)
        return out

    def spent_today(self) -> float:
        days = self._read()
        if "corrupto" in days:
            return float("inf")
        return days.get(self._today().isoformat(), 0.0)

    def spent_month(self) -> float:
        days = self._read()
        if "corrupto" in days:
            return float("inf")
        prefix = self._today().strftime("%Y-%m-")
        return sum(v for k, v in days.items() if k.startswith(prefix))

    def add(self, usd: float) -> None:
        if usd <= 0:
            return
        with self._lock:
            days = self._read()
            days.pop("corrupto", None)
            key = self._today().isoformat()
            days[key] = round(days.get(key, 0.0) + usd, 10)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps({"days": days}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(self.path)


@dataclass(frozen=True)
class ModeDecision:
    mode: WebMode
    note: str | None = None  # por qué no se usó el modo pedido


class Limits:
    def __init__(
        self,
        config: LimitsConfig,
        ledger: SpendLedger,
        *,
        clock: SecondsClock = time.time,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger
        self._clock = clock
        # Se lee en cada pedido: ARENA_KILL y ARENA_MODE pueden cambiar sin reiniciar.
        self._environ = os.environ if environ is None else environ
        self._hits: dict[str, deque[float]] = {}
        self._active = 0
        self._lock = threading.Lock()

    # --- interruptores -------------------------------------------------------
    @property
    def killed(self) -> bool:
        return self._environ.get("ARENA_KILL", "").strip() == "1"

    @property
    def live_enabled(self) -> bool:
        return self._environ.get("ARENA_MODE", "").strip().lower() == "live"

    @property
    def active_runs(self) -> int:
        return self._active

    # --- gasto ---------------------------------------------------------------
    def over_daily_cap(self) -> bool:
        return self.ledger.spent_today() >= self.config.daily_cap_usd

    def over_monthly_cap(self) -> bool:
        return self.ledger.spent_month() >= self.config.monthly_cap_usd

    def record_spend(self, usd: float) -> None:
        self.ledger.add(usd)

    def alerts(self) -> list[str]:
        """Alertas del tope mensual: ``"90"`` incluye a ``"50"``."""
        cap = self.config.monthly_cap_usd
        if cap <= 0:
            return ["90", "50"]
        ratio = self.ledger.spent_month() / cap
        out: list[str] = []
        if ratio >= 0.9:
            out.append("90")
        if ratio >= 0.5:
            out.append("50")
        return out

    # --- modo ----------------------------------------------------------------
    def resolve_mode(self, requested: WebMode, *, has_cassette: bool) -> ModeDecision:
        fallback: WebMode = "replay" if has_cassette else "fake"
        fallback_label = "replay" if has_cassette else "sintético (no hay cassette)"
        if self.killed:
            return ModeDecision(fallback, f"interruptor ARENA_KILL activo: se usa {fallback_label}")
        if requested == "replay" and not has_cassette:
            return ModeDecision("fake", "no hay cassette configurado: se usa modo sintético")
        if requested != "live":
            return ModeDecision(requested)
        if not self.live_enabled:
            return ModeDecision(fallback, f"modo live apagado (requiere ARENA_MODE=live): se usa {fallback_label}")
        if self.over_daily_cap():
            return ModeDecision(fallback, f"tope diario de gasto alcanzado: se usa {fallback_label}")
        if self.over_monthly_cap():
            return ModeDecision(fallback, f"tope mensual de gasto alcanzado: se usa {fallback_label}")
        return ModeDecision("live")

    # --- validaciones --------------------------------------------------------
    def check_prompt(self, prompt: str | None) -> None:
        if prompt is not None and len(prompt) > self.config.max_prompt_chars:
            raise LimitError(
                f"el prompt tiene {len(prompt)} caracteres; el máximo es {self.config.max_prompt_chars}", 400
            )

    def check_live_models(self, models: Iterable[str]) -> None:
        expensive = [m for m in models if m not in CHEAP_LIVE_MODELS and not m.startswith(OLLAMA_PREFIX)]
        if expensive:
            allowed = ", ".join(sorted(CHEAP_LIVE_MODELS)) + ", ollama/*"
            raise LimitError(
                f"en modo live solo se permiten modelos baratos ({allowed}); rechazado: " + ", ".join(expensive), 400
            )

    def cap_task(self, task: AgentTask) -> AgentTask:
        """Acota pasos y tokens para live. En replay no se toca: cambiaría el hash de la petición."""
        return task.model_copy(
            update={
                "max_steps": min(task.max_steps, self.config.max_steps),
                "max_tokens": min(task.max_tokens, self.config.max_tokens),
            }
        )

    def check_rate(self, ip: str) -> None:
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(ip, deque())
            while hits and now - hits[0] >= 60.0:
                hits.popleft()
            if len(hits) >= self.config.per_ip_per_minute:
                raise LimitError(
                    f"demasiadas corridas desde esta IP: máximo {self.config.per_ip_per_minute} por minuto", 429
                )
            hits.append(now)

    def acquire(self) -> None:
        with self._lock:
            if self._active >= self.config.max_concurrent:
                raise LimitError(
                    f"ya hay {self._active} corridas en curso (máximo {self.config.max_concurrent}); espera a que "
                    "termine una",
                    429,
                )
            self._active += 1

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)

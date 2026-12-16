"""UI web local: la misma tarea en hasta 3 modelos, columnas que se llenan en vivo por SSE.

FastAPI + Jinja2 + HTMX (opcional) + JS mínimo propio. Sin build. Rutas:

- ``GET /``: formulario (tarea, hasta 3 modelos, modo, prompt opcional).
- ``POST /runs``: valida límites, lanza la corrida en segundo plano y redirige.
- ``GET /runs/{id}``: 3 columnas; ``GET /runs/{id}/events``: SSE ``step`` y ``done``.
- ``GET /leaderboard``, ``GET /traces/{run_id}``, ``GET /healthz``.

Honestidad de datos: cada columna muestra el origen (``sintético``, ``ollama:<modelo>``,
``replay de <source>`` o ``live``). Modo por defecto: replay si hay cassette, si no sintético.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import os
import re
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import RequestResponseEndpoint

from arena.agent.loop import run_side_by_side
from arena.agent.tasks import AgentTask, load_task
from arena.providers.base import Provider
from arena.providers.fake import ScriptedProvider, reservas_demo_script
from arena.providers.pricing import PriceTable, load_pricing
from arena.providers.registry import make_candidate
from arena.providers.replay import Cassette, ReplayProvider
from arena.trace.schema import RunTrace, StepTrace
from arena.trace.store import TraceStore
from arena.web.limits import WEB_MODES, LimitError, Limits, LimitsConfig, SpendLedger, WebMode
from arena.web.sse import Column, Session, SessionRegistry, stream_session

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
PROJECT_ROOT = WEB_DIR.parents[2]

DEFAULT_MODELS = ("claude-haiku-5-5", "gemini-3.5-flash-lite", "deepseek-v4.1-flash-maas")
# Orden de columnas cuando el cassette trae estos modelos.
REPLAY_ORDER = ("ollama/qwen3:4b", "ollama/llama3.2:3b", "ollama/deepseek-r1:8b")
MAX_MODELS = 3
MAX_BODY_BYTES = 16_000
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SESSION_ID = re.compile(r"^[0-9a-f]{32}$")

MODE_LABELS: dict[str, str] = {
    "fake": "Sintético (guion fijo, sin red ni costo)",
    "replay": "Replay (respuestas grabadas, sin red ni costo)",
    "ollama": "Ollama local (gratis)",
    "live": "Live (APIs pagas, con topes)",
}

HTMX_URL = "https://unpkg.com/htmx.org@2.0.4/dist/htmx.min.js"
HTMX_SSE_URL = "https://unpkg.com/htmx-ext-sse@2.2.2/sse.js"

CSP = (
    "default-src 'self'; script-src 'self' https://unpkg.com; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)

PENDING_STATUSES = {"pending", "pendiente", "pending_real_run", "pendiente de corrida real"}


# --- origen honesto ----------------------------------------------------------
def source_label(source: str) -> str:
    if source == "synthetic":
        return "sintético"
    if source.startswith("ollama:"):
        return source
    if source.startswith("live:") or source == "live":
        return "live"
    return source


def source_badge(mode: str, source: str) -> str:
    """Etiqueta visible de la columna. En replay se nombra el origen grabado."""
    if mode == "replay":
        return "replay de " + ("sintético" if source == "synthetic" else source)
    if mode == "fake":
        return "sintético"
    return source_label(source)


def badge_kind(badge: str) -> str:
    if badge.startswith("replay"):
        return "replay"
    if badge == "sintético":
        return "synthetic"
    if badge.startswith("ollama:"):
        return "ollama"
    if badge == "live":
        return "live"
    return "other"


# --- formato -----------------------------------------------------------------
def fmt_usd(value: float | None, verified: bool = True) -> str:
    if value is None:
        return "—"
    return f"${value:.6f}" + ("" if verified else "*")


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f} ms" if value < 10 else f"{value:,.0f} ms".replace(",", " ")


def fmt_num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f} %"


def step_view(step: StepTrace) -> dict[str, Any]:
    return {
        "step": step.step + 1,
        "tools": [{"name": c.tool_name, "is_error": c.is_error} for c in step.tool_calls],
        "tokens_in": step.tokens_in,
        "tokens_out": step.tokens_out,
        "tokens_reasoning": step.tokens_reasoning,
        "cache_read": step.cache_read,
        "cache_write": step.cache_write,
        "usage_reported": step.usage_reported,
        "cost_usd": step.cost_usd,
        "price_verified": step.price_verified,
        "ttft_ms": step.ttft_ms,
        "latency_ms": step.latency_ms,
        "finish_reason": step.finish_reason,
        "text": step.text[:280],
    }


def run_view(run: RunTrace, column: int, badge: str) -> dict[str, Any]:
    return {
        "column": column,
        "model": run.model_id,
        "run_id": run.run_id,
        "status": run.status,
        "source": run.source,
        "badge": badge,
        "steps": len(run.steps),
        "tool_calls": run.tool_call_count,
        "tokens": run.tokens,
        "cost_usd": run.cost_usd,
        "price_verified": run.price_verified,
        "first_ttft_ms": run.first_ttft_ms,
        "latency_ms": total_latency(run)[0],
        "latency_label": total_latency(run)[1],
        "final_text": run.final_text[:600],
        "error": run.error,
    }


def total_latency(run: RunTrace) -> tuple[float, str]:
    """Latencia total a mostrar. En replay el reloj de pared está acelerado (ARENA_REPLAY_SPEED):
    se muestra la suma de las latencias grabadas de cada paso, rotulada."""
    if run.replayed:
        return round(sum(step.latency_ms for step in run.steps), 3), "total grabado"
    return run.latency_ms, "total"


# --- catálogo de tareas --------------------------------------------------------
@dataclass(frozen=True)
class TaskEntry:
    task: AgentTask
    label: str


def _suite_tasks() -> list[TaskEntry]:
    """Tareas de ``arena.evals.suites`` si existe; si falta o falla, ninguna."""
    try:
        module = importlib.import_module("arena.evals.suites")
    except ImportError:
        return []
    loader: Any = getattr(module, "load_suites", None)
    if not callable(loader):
        return []
    try:
        suites: Any = loader()
    except Exception:
        return []
    out: list[TaskEntry] = []
    for suite in suites:
        name = str(getattr(suite, "name", "suite"))
        for task in getattr(suite, "tasks", []):
            if isinstance(task, AgentTask):
                out.append(TaskEntry(task, f"{name} · {task.id}"))
    return out


class TaskCatalog:
    """Carga perezosa: smoke (``datasets/smoke/*.yaml``) y luego las suites, si existen."""

    def __init__(self, smoke_dir: Path, *, include_suites: bool = True) -> None:
        self.smoke_dir = smoke_dir
        self.include_suites = include_suites
        self._entries: dict[str, TaskEntry] | None = None

    def entries(self) -> dict[str, TaskEntry]:
        if self._entries is None:
            entries: dict[str, TaskEntry] = {}
            if self.smoke_dir.is_dir():
                for path in sorted(self.smoke_dir.glob("*.yaml")):
                    try:
                        task = load_task(path)
                    except Exception:
                        continue
                    entries[task.id] = TaskEntry(task, f"smoke · {task.id}")
            if self.include_suites:
                for entry in _suite_tasks():
                    entries.setdefault(entry.task.id, entry)
            self._entries = entries
        return self._entries

    def get(self, task_id: str) -> AgentTask | None:
        entry = self.entries().get(task_id)
        return None if entry is None else entry.task


# --- leaderboard ---------------------------------------------------------------
@dataclass(frozen=True)
class LeaderRow:
    model: str
    source: str
    status: str
    score: float | None
    ci: tuple[float, float] | None
    pass_rate: float | None
    cost_usd: float | None
    pending: bool
    family: str | None = None
    judge: str | None = None
    cost_reference: float | None = None


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _row(raw: dict[str, Any]) -> LeaderRow:
    ci_raw: Any = raw.get("ci", raw.get("score_ci"))
    ci: tuple[float, float] | None = None
    if isinstance(ci_raw, list | tuple) and len(cast(Sequence[Any], ci_raw)) == 2:
        lo, hi = _float(cast(Sequence[Any], ci_raw)[0]), _float(cast(Sequence[Any], ci_raw)[1])
        ci = None if lo is None or hi is None else (lo, hi)
    elif _float(raw.get("ci_low")) is not None and _float(raw.get("ci_high")) is not None:
        ci = (cast(float, _float(raw.get("ci_low"))), cast(float, _float(raw.get("ci_high"))))
    status = str(raw.get("status") or "")
    pending = status.strip().lower() in PENDING_STATUSES
    score = _float(raw.get("score", raw.get("final_score", raw.get("mean_score"))))
    judge = raw.get("judge_model")
    family = raw.get("family")
    judge_family = raw.get("judge_family")
    judge_text = None if not judge else f"{judge} ({judge_family})" if judge_family else str(judge)
    return LeaderRow(
        model=str(raw.get("candidate_id") or raw.get("model") or raw.get("model_id") or "?"),
        source=str(raw.get("source") or "—"),
        status="pendiente de corrida real" if pending else (("medido" if status == "measured" else status) or "—"),
        score=score,
        ci=ci,
        pass_rate=_float(raw.get("pass_rate")),
        cost_usd=_float(raw.get("cost_usd", raw.get("cost_usd_total"))),
        pending=pending,
        family=str(family) if family else None,
        judge=judge_text,
        cost_reference=_float(raw.get("cost_usd_equivalent_reference")),
    )


def load_leaderboard(path: Path | None) -> tuple[list[LeaderRow], dict[str, Any]] | None:
    """Filas y metadatos de ``leaderboard.json``. Acepta lista de filas o ``{"rows": [...]}``."""
    if path is None or not path.is_file():
        return None
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    meta: dict[str, Any] = {}
    items: Any = raw
    if isinstance(raw, dict):
        data = cast(dict[str, Any], raw)
        items = data.get("rows", [])
        meta = {k: v for k, v in data.items() if k != "rows" and isinstance(v, str | int | float)}
    if not isinstance(items, list):
        return None
    rows = [_row(cast(dict[str, Any], r)) for r in cast(list[Any], items) if isinstance(r, dict)]
    return rows, meta


# --- registro de corridas web (modo por run_id) ----------------------------------
class WebRunIndex:
    """``web-runs.jsonl`` junto a las trazas: guarda el modo y la etiqueta de cada corrida web.

    La traza de un replay conserva el ``source`` grabado (p. ej. ``live:claude:...``); sin este
    índice la página de traza no sabría que fue un replay.
    """

    def __init__(self, root: Path) -> None:
        self.path = root / "web-runs.jsonl"

    def add(self, run_id: str, session_id: str, mode: str, badge: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"run_id": run_id, "session_id": session_id, "mode": mode, "badge": badge})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def badge_for(self, run_id: str) -> str | None:
        if not self.path.is_file():
            return None
        found: str | None = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                item: Any = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                entry = cast(dict[str, Any], item)
                if entry.get("run_id") == run_id:
                    found = str(entry.get("badge"))
        return found


def _env_speed() -> float:
    try:
        value = float(os.environ.get("ARENA_REPLAY_SPEED", "1") or 1)
    except ValueError:
        return 1.0
    return value if value > 0 else 1.0


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "desconocido"


def _first(form: dict[str, list[str]], key: str) -> str:
    values = form.get(key) or [""]
    return values[0].strip()


def load_ace(path: Path | None) -> dict[str, Any] | None:
    """Lee ``ace.json`` (AceReport o ``{"status": "pending"}``). ``None`` si no existe o no es válido."""
    if path is None or not path.is_file():
        return None
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], data) if isinstance(data, dict) else None


def form_default_models(cassette: Path | None) -> list[str]:
    """Columnas propuestas en el formulario. Con cassette, los modelos grabados (sin variantes
    ``?...``): así la pantalla no sugiere que un modelo pago corrió."""
    if cassette is None:
        return list(DEFAULT_MODELS)
    tape = Cassette.load(cassette)
    recorded = {r.model for items in tape.entries.values() for r in items if "?" not in r.model}
    order = {model: index for index, model in enumerate(REPLAY_ORDER)}
    chosen = sorted(recorded, key=lambda m: (order.get(m, len(order)), m))[:3]
    return chosen or list(DEFAULT_MODELS)


def create_app(
    *,
    store_dir: str | Path,
    cassette_path: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
    ace_path: str | Path | None = None,
    mode: str | None = None,
    prices: PriceTable | None = None,
    realtime: bool = True,
    replay_speed: float | None = None,
    limits: Limits | None = None,
    tasks_dir: str | Path | None = None,
    include_suites: bool = True,
    keepalive_s: float = 15.0,
) -> FastAPI:
    """App FastAPI. ``realtime=False`` (tests) no duerme las latencias del guion ni del cassette."""
    price_table = prices or load_pricing()
    store_root = Path(store_dir)
    store = TraceStore(store_root)
    web_index = WebRunIndex(store_root)
    cassette = Path(cassette_path) if cassette_path else None
    has_cassette = cassette is not None and cassette.is_file()
    board_path = Path(leaderboard_path) if leaderboard_path else None
    ace_file = Path(ace_path) if ace_path else None
    speed = replay_speed or _env_speed()
    lim = limits or Limits(LimitsConfig.from_env(), SpendLedger(store_root / "spend.json"))
    smoke_dir = Path(tasks_dir) if tasks_dir else PROJECT_ROOT / "datasets" / "smoke"
    if not smoke_dir.is_dir():
        smoke_dir = Path.cwd() / "datasets" / "smoke"
    catalog = TaskCatalog(smoke_dir, include_suites=include_suites)
    registry = SessionRegistry()
    background: set[asyncio.Task[None]] = set()

    configured = (mode or os.environ.get("ARENA_MODE") or "").strip().lower()
    fallback_mode: WebMode = "replay" if has_cassette else "fake"
    default_mode: WebMode = configured if configured in WEB_MODES else fallback_mode
    default_models = form_default_models(cassette if default_mode == "replay" and has_cassette else None)

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    env_filters = cast(dict[str, Any], templates.env.filters)  # pyright: ignore[reportUnknownMemberType]
    env_filters.update(usd=fmt_usd, ms=fmt_ms, num=fmt_num, pct=fmt_pct)
    env_globals = cast(dict[str, Any], templates.env.globals)  # pyright: ignore[reportUnknownMemberType]
    env_globals.update(badge_kind=badge_kind, htmx_url=HTMX_URL, htmx_sse_url=HTMX_SSE_URL)

    def render(name: str, **ctx: Any) -> str:
        return templates.get_template(name).render(**ctx)

    def page(request: Request, name: str, status_code: int = 200, **ctx: Any) -> HTMLResponse:
        base: dict[str, Any] = {"alerts": lim.alerts(), "killed": lim.killed}
        base.update(ctx)
        return templates.TemplateResponse(request, name, base, status_code=status_code)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        yield
        for job in list(background):
            job.cancel()
        await asyncio.gather(*background, return_exceptions=True)

    app = FastAPI(title="Agent Arena", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    # --- proveedores ---------------------------------------------------------
    def build_pairs(run_mode: WebMode, models: Sequence[str]) -> list[tuple[Provider, str]]:
        if run_mode == "fake":
            return [(ScriptedProvider(reservas_demo_script(), realtime=realtime), m) for m in models]
        if run_mode == "replay":
            assert cassette is not None
            tape = Cassette.load(cassette)
            return [
                (ReplayProvider(tape, price_table.provider_for(m), realtime=realtime, speed=speed), m) for m in models
            ]
        if run_mode == "ollama":
            return [(make_candidate(m, "ollama", price_table), m) for m in models]
        return [(make_candidate(m, "live", price_table, allow_spend=True), m) for m in models]

    async def execute(
        session: Session, pairs: list[tuple[Provider, str]], task: AgentTask, prompt: str | None, run_mode: WebMode
    ) -> None:
        async def on_step(step: StepTrace) -> None:
            view = step_view(step)
            column = session.column_of(step.model_id)
            html = render("_step_row.html", s=view)
            await session.publish("step", {"column": column, "model": step.model_id, "step": view, "html": html})

        try:
            runs = await run_side_by_side(pairs, task, price_table, prompt=prompt, on_step=on_step)
            if run_mode == "live":
                lim.record_spend(sum(r.cost_usd or 0.0 for r in runs))
            notes: list[str] = []
            summaries: list[dict[str, Any]] = []
            for run in runs:
                column = session.column_of(run.model_id)
                badge = source_badge(run_mode, run.source)
                try:
                    await asyncio.to_thread(store.save, run)
                    await asyncio.to_thread(web_index.add, run.run_id, session.id, run_mode, badge)
                except OSError as exc:
                    notes.append(f"no se pudo guardar la traza {run.run_id}: {exc}")
                view = run_view(run, column, badge)
                view["html"] = render("_column_summary.html", r=view)
                summaries.append(view)
            await session.publish("done", {"runs": summaries, "error": "; ".join(notes) or None})
        except Exception as exc:
            await session.publish("done", {"runs": [], "error": f"{type(exc).__name__}: {exc}"})
        finally:
            lim.release()
            await session.publish("done", {"runs": [], "error": "corrida cancelada"})

    # --- rutas -----------------------------------------------------------------
    def form_context(**extra: Any) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "tasks": [(tid, e.label) for tid, e in catalog.entries().items()],
            "known_models": sorted(price_table.models),
            "default_models": default_models,
            "modes": [(m, MODE_LABELS[m]) for m in WEB_MODES],
            "default_mode": default_mode,
            "has_cassette": has_cassette,
            "live_enabled": lim.live_enabled,
            "max_prompt_chars": lim.config.max_prompt_chars,
            "error": None,
            "values": {},
        }
        ctx.update(extra)
        return ctx

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return page(request, "index.html", **form_context())

    def form_error(request: Request, message: str, status: int, values: dict[str, Any]) -> HTMLResponse:
        if request.headers.get("HX-Request") == "true":
            return HTMLResponse(render("_form_error.html", error=message), status_code=status)
        return page(request, "index.html", status_code=status, **form_context(error=message, values=values))

    @app.post("/runs", response_model=None)
    async def create_run(request: Request) -> Response:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return HTMLResponse("pedido demasiado grande", status_code=413)
        form = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
        task_id = _first(form, "task")
        models = [m.strip() for m in form.get("model", []) if m.strip()]
        requested = _first(form, "mode") or default_mode
        prompt_raw = (form.get("prompt") or [""])[0]
        prompt = prompt_raw if prompt_raw.strip() else None
        values: dict[str, Any] = {"task": task_id, "models": models, "mode": requested, "prompt": prompt_raw}

        try:
            lim.check_prompt(prompt)
            lim.check_rate(_client_ip(request))
            task = catalog.get(task_id)
            if task is None:
                raise LimitError("elige una tarea de la lista", 400)
            if not models:
                raise LimitError("elige al menos un modelo", 400)
            if len(models) > MAX_MODELS:
                raise LimitError(f"máximo {MAX_MODELS} modelos por corrida", 400)
            if len(set(models)) != len(models):
                raise LimitError("no repitas modelos: cada columna es un modelo distinto", 400)
            for m in models:
                try:
                    price_table.provider_for(m)
                except KeyError:
                    raise LimitError(f"modelo desconocido: {m}", 400) from None
            if requested not in WEB_MODES:
                raise LimitError(f"modo desconocido: {requested}", 400)
            decision = lim.resolve_mode(requested, has_cassette=has_cassette)
            run_mode = decision.mode
            note = decision.note
            if run_mode == "live":
                lim.check_live_models(models)
                task = lim.cap_task(task)
            if run_mode == "ollama" and any(not m.startswith("ollama/") for m in models):
                raise LimitError("el modo Ollama solo acepta modelos ollama/<modelo>", 400)
            if run_mode == "replay" and prompt is not None:
                extra = "el prompt propio no está grabado en el cassette: el replay puede fallar"
                note = f"{note}; {extra}" if note else extra
            try:
                pairs = build_pairs(run_mode, models)
            except (ValueError, PermissionError, RuntimeError, KeyError) as exc:
                raise LimitError(str(exc), 400) from None
            lim.acquire()
        except LimitError as exc:
            return form_error(request, exc.message, exc.status_code, values)

        columns = [
            Column(model=m, source=p.source_for(m), badge=source_badge(run_mode, p.source_for(m))) for p, m in pairs
        ]
        session = registry.create(task_id=task.id, mode=run_mode, columns=columns, mode_note=note)
        job = asyncio.create_task(execute(session, pairs, task, prompt, run_mode))
        background.add(job)
        job.add_done_callback(background.discard)

        url = f"/runs/{session.id}"
        if request.headers.get("HX-Request") == "true":
            return Response(status_code=200, headers={"HX-Redirect": url})
        return RedirectResponse(url, status_code=303)

    def not_found(request: Request, message: str) -> HTMLResponse:
        return page(request, "error.html", status_code=404, message=message)

    @app.get("/runs/{session_id}", response_class=HTMLResponse)
    async def run_page(request: Request, session_id: str) -> HTMLResponse:
        session = registry.get(session_id) if _SESSION_ID.match(session_id) else None
        if session is None:
            return not_found(request, "Esa corrida no existe o ya se descartó de la memoria.")
        rows: list[list[str]] = [[] for _ in session.columns]
        summaries: list[str | None] = [None for _ in session.columns]
        error: str | None = None
        for ev in session.events:
            column = int(ev.data.get("column", -1))
            if ev.event == "step" and 0 <= column < len(rows):
                rows[column].append(str(ev.data["html"]))
            elif ev.event == "done":
                error = cast(str | None, ev.data.get("error"))
                for run in cast(list[dict[str, Any]], ev.data.get("runs", [])):
                    c = int(run.get("column", -1))
                    if 0 <= c < len(summaries):
                        summaries[c] = str(run["html"])
        task_entry = catalog.entries().get(session.task_id)
        return page(
            request,
            "run.html",
            session=session,
            rows=rows,
            summaries=summaries,
            error=error,
            after=len(session.events) - 1,
            task_label=task_entry.label if task_entry else session.task_id,
            mode_label=MODE_LABELS.get(session.mode, session.mode),
        )

    @app.get("/runs/{session_id}/events", response_model=None)
    async def run_events(request: Request, session_id: str, after: int = -1) -> Response:
        session = registry.get(session_id) if _SESSION_ID.match(session_id) else None
        if session is None:
            return JSONResponse({"error": "sesión desconocida"}, status_code=404)
        last = request.headers.get("Last-Event-ID", "")
        if last.strip().isdigit():
            after = max(after, int(last))
        return StreamingResponse(
            stream_session(session, after=after, keepalive_s=keepalive_s),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/leaderboard", response_class=HTMLResponse)
    async def leaderboard(request: Request) -> HTMLResponse:
        loaded = load_leaderboard(board_path)
        rows, meta = loaded if loaded is not None else ([], {})
        return page(request, "leaderboard.html", rows=rows, meta=meta, loaded=loaded is not None)

    @app.get("/ace", response_class=HTMLResponse)
    async def ace(request: Request) -> HTMLResponse:
        report = load_ace(ace_file)
        return page(request, "ace.html", report=report, loaded=report is not None)

    @app.get("/traces/{run_id}", response_class=HTMLResponse)
    async def trace_page(request: Request, run_id: str) -> HTMLResponse:
        run = await asyncio.to_thread(store.load_db, run_id) if _RUN_ID.match(run_id) else None
        if run is None:
            return not_found(request, "No hay una traza con ese id en la carpeta de trazas.")
        badge = await asyncio.to_thread(web_index.badge_for, run_id)
        return page(
            request,
            "trace.html",
            run=run,
            badge=badge or source_label(run.source),
            badge_from_index=badge is not None,
            steps=run.steps,
            total=total_latency(run),
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "default_mode": default_mode,
            "live_enabled": lim.live_enabled,
            "kill": lim.killed,
            "has_cassette": has_cassette,
            "active_runs": lim.active_runs,
            "alerts": lim.alerts(),
        }

    app.state.limits = lim
    app.state.registry = registry
    app.state.background = background
    return app

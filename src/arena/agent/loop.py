"""Bucle de agente: pensar, llamar tool, observar. Una ``StepTrace`` por llamada al modelo."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence

from arena.agent.simenv import SimEnv, make_env
from arena.agent.tasks import AgentTask
from arena.agent.tools import execute_tool
from arena.providers.base import (
    Clock,
    GenerateRequest,
    Message,
    Provider,
    ProviderError,
    ProviderResponse,
    ToolResultsMessage,
    UserMessage,
    now,
    request_hash,
    sha256_json,
)
from arena.providers.pricing import PriceTable
from arena.trace.schema import RunStatus, RunTrace, StepTrace, ToolCallTrace

# "other" (pause_turn de Claude, OTHER de Gemini, stream sin finish_reason) no es éxito.
_STATUS_BY_FINISH: dict[str, RunStatus] = {
    "stop": "ok",
    "length": "truncated",
    "refusal": "refused",
    "content_filter": "content_filter",
}

StepCallback = Callable[[StepTrace], Awaitable[None]]

PLAYBOOK_HEADER = "Reglas aprendidas (aprobadas por una persona):"


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def system_with_playbook(system: str, playbook: Sequence[str]) -> str:
    """Agrega las reglas del playbook (ACE) al final del system prompt."""
    if not playbook:
        return system
    rules = "\n".join(f"- {rule}" for rule in playbook)
    return f"{system.rstrip()}\n\n{PLAYBOOK_HEADER}\n{rules}"


async def run_agent(
    provider: Provider,
    model: str,
    task: AgentTask,
    prices: PriceTable,
    *,
    env: SimEnv | None = None,
    run_id: str | None = None,
    clock: Clock = now,
    playbook: Sequence[str] = (),
    prompt: str | None = None,
    on_step: StepCallback | None = None,
) -> RunTrace:
    """Corre ``task`` en ``model``.

    ``prompt`` reemplaza ``task.prompt`` (p. ej. con contexto RAG ya recuperado).
    ``on_step`` se llama al cerrar cada paso (la UI lo usa para streaming por SSE).
    """
    env = env or make_env(task.env, task.faults)
    tools = {t.spec.name: t for t in env.tools()}
    specs = tuple(t.spec for t in tools.values())
    run_id = run_id or new_run_id()
    system = system_with_playbook(task.system, playbook)
    messages: list[Message] = [UserMessage(prompt if prompt is not None else task.prompt)]
    steps: list[StepTrace] = []
    status: RunStatus = "max_steps"
    final_text = ""
    error: str | None = None
    started = clock()

    for index in range(task.max_steps):
        request = GenerateRequest(
            model=model,
            system=system,
            messages=tuple(messages),
            tools=specs,
            max_tokens=task.max_tokens,
        )
        req_hash = request_hash(provider.name, request)
        try:
            response = await provider.generate(request)
        except ProviderError as exc:
            status, error = "error", str(exc)
            break

        tool_traces: list[ToolCallTrace] = []
        calls = response.assistant.tool_calls
        run_tools = bool(calls) and response.finish_reason in ("tool_calls", "stop")
        if run_tools:
            results = [execute_tool(tools, call) for call in calls]
            tool_traces = [
                ToolCallTrace(
                    call_id=call.id,
                    tool_name=call.name,
                    tool_args=call.arguments,
                    tool_result=result.content,
                    tool_result_hash=sha256_json(result.content),
                    is_error=result.is_error,
                    parse_error=call.parse_error,
                )
                for call, result in zip(calls, results, strict=True)
            ]
            messages.append(response.assistant)
            messages.append(ToolResultsMessage(tuple(results)))
        step = _step_trace(run_id, index, provider.name, model, response, req_hash, tool_traces, prices)
        steps.append(step)
        if on_step is not None:
            await on_step(step)

        if run_tools:
            continue
        final_text = response.assistant.text
        status = _STATUS_BY_FINISH.get(response.finish_reason, "error")
        if status == "error":
            error = f"fin inesperado del modelo: {response.raw_finish_reason or response.finish_reason}"
        break

    return RunTrace(
        run_id=run_id,
        task_id=task.id,
        provider=provider.name,
        model_id=model,
        source=steps[0].source if steps else provider.source_for(model),
        started_at=started,
        ended_at=clock(),
        status=status,
        final_text=final_text,
        error=error,
        steps=steps,
        env_final_state=env.state(),
        playbook=list(playbook),
    )


def _step_trace(
    run_id: str,
    index: int,
    provider: str,
    model: str,
    response: ProviderResponse,
    req_hash: str,
    tool_traces: list[ToolCallTrace],
    prices: PriceTable,
) -> StepTrace:
    usage = response.usage
    # Sin usage reportado no se inventa un costo de 0: queda desconocido.
    cost = prices.cost(model, usage) if usage.reported else None
    return StepTrace(
        run_id=run_id,
        step=index,
        provider=provider,
        model_id=model,
        source=response.source,
        replayed=response.replayed,
        t_start=response.t_start,
        t_first_token=response.t_first_token,
        t_end=response.t_end,
        tokens_in=usage.tokens_in,
        cache_read=usage.cache_read,
        cache_write=usage.cache_write,
        tokens_out=usage.tokens_out,
        tokens_reasoning=usage.tokens_reasoning,
        usage_reported=usage.reported,
        cost_usd=None if cost is None else cost.usd,
        price_verified=False if cost is None else cost.verified,
        finish_reason=response.finish_reason,
        raw_finish_reason=response.raw_finish_reason,
        tool_calls=tool_traces,
        request_hash=req_hash,
        text=response.assistant.text,
    )


def _crashed_run(provider: Provider, model: str, task: AgentTask, exc: BaseException) -> RunTrace:
    t = now()
    return RunTrace(
        run_id=new_run_id(),
        task_id=task.id,
        provider=provider.name,
        model_id=model,
        source=provider.source_for(model),
        started_at=t,
        ended_at=t,
        status="error",
        error=f"{type(exc).__name__}: {exc}",
    )


async def run_side_by_side(
    providers: Sequence[tuple[Provider, str]],
    task: AgentTask,
    prices: PriceTable,
    *,
    playbook: Sequence[str] = (),
    prompt: str | None = None,
    on_step: StepCallback | None = None,
) -> list[RunTrace]:
    """Corre la misma tarea en varios modelos a la vez, cada uno con su propio entorno.

    Un fallo inesperado en un modelo no borra las trazas de los demás.
    """
    results = await asyncio.gather(
        *(
            run_agent(provider, model, task, prices, playbook=playbook, prompt=prompt, on_step=on_step)
            for provider, model in providers
        ),
        return_exceptions=True,
    )
    runs: list[RunTrace] = []
    for (provider, model), result in zip(providers, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result
            runs.append(_crashed_run(provider, model, task, result))
        else:
            runs.append(result)
    return runs

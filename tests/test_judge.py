"""Juez LLM: elección de familia, parseo robusto, reintento y pares en dos órdenes."""

from __future__ import annotations

import itertools

import pytest

from arena.evals.judge import LLMJudge, family, judge_for, parse_score, parse_winner
from arena.evals.models import EvalTask
from arena.providers.base import AssistantMessage, GenerateRequest, ProviderResponse, Usage, UserMessage
from arena.providers.fake import ScriptedProvider, ScriptedTurn
from arena.providers.pricing import PriceTable

CANDIDATES = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "deepseek-v4.1-flash-maas",
    "ollama/qwen3:4b",
    "ollama/llama3.2:3b",
    "ollama/deepseek-r1:8b",
    "ollama/deepseek-r1:8b?label=ace",
    "ollama/llama3.2:3b?temperature=0",
]
JUDGES = [
    "claude-haiku-5-5",
    "ollama/qwen3:4b?label=ace",
    "gemini-3.5-flash-lite",
    "deepseek-v4.1-flash-maas",
    "ollama/qwen3:4b",
    "ollama/llama3.2:3b",
    "ollama/deepseek-r1:8b",
]


def _task(task_id: str = "t1", rubric: str | None = "Debe decir la capital correcta.") -> EvalTask:
    return EvalTask(id=task_id, system="sys", prompt="¿Capital de Perú?", rubric=rubric, expected="Lima")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-haiku-5-5", "claude"),
        ("gemini-3.5-flash-lite", "gemini"),
        ("deepseek-v4.1-flash-maas", "deepseek"),
        ("ollama/qwen3:4b", "qwen"),
        ("ollama/llama3.2:3b", "llama"),
        ("ollama/deepseek-r1:8b", "qwen"),  # destilado sobre Qwen3: familia base, no la marca
        ("ollama/qwen3:4b?temperature=0.7&label=ace", "qwen"),
        ("ollama/deepseek-r1:8b?label=ace", "qwen"),
        ("ollama/llama3.2:3b?temperature=0", "llama"),
    ],
)
def test_family(model: str, expected: str) -> None:
    assert family(model) == expected


def test_judge_for_live_defaults(prices: PriceTable) -> None:
    assert judge_for("claude-sonnet-5-5", [], prices) == "gemini-3.5-flash-lite"
    assert judge_for("gemini-3.8-flash", [], prices) == "claude-haiku-5-5"
    assert judge_for("deepseek-v4.1-flash-maas", [], prices) == "claude-haiku-5-5"
    # Preferido disponible gana aunque no sea el primero de la lista.
    assert judge_for("claude-haiku-5-5", ["ollama/qwen3:4b", "gemini-3.5-flash-lite"], prices) == (
        "gemini-3.5-flash-lite"
    )


def test_judge_for_ollama(prices: PriceTable) -> None:
    assert judge_for("ollama/qwen3:4b", ["ollama/qwen3:4b", "ollama/llama3.2:3b"], prices) == "ollama/llama3.2:3b"
    assert judge_for("ollama/deepseek-r1:8b", ["ollama/qwen3:4b", "claude-haiku-5-5"], prices) == ("claude-haiku-5-5")
    with pytest.raises(ValueError, match="otra familia"):
        judge_for("ollama/qwen3:4b", [], prices)
    with pytest.raises(ValueError, match="otra familia"):
        judge_for("ollama/qwen3:4b", ["ollama/qwen3:4b"], prices)


def test_family_override() -> None:
    assert family("ollama/mistral-x:7b", {"ollama/mistral-x:7b": "qwen3"}) == "qwen"
    assert family("ollama/mistral-x:7b?label=ace", {"mistral-x:7b": "llama"}) == "llama"
    assert family("ollama/deepseek-r1:8b", {"deepseek-r1:8b": "deepseek2"}) == "deepseek"
    assert family("ollama/qwen3:4b", {"otro": "llama"}) == "qwen"


DEMO = ["ollama/deepseek-r1:8b", "ollama/qwen3:4b", "ollama/llama3.2:3b"]


def test_demo_judges_cross_base_family(prices: PriceTable) -> None:
    """Demo local: llama juzga a los dos modelos de familia Qwen; uno Qwen juzga a llama."""
    assert judge_for("ollama/deepseek-r1:8b", DEMO, prices) == "ollama/llama3.2:3b"
    assert judge_for("ollama/qwen3:4b", DEMO, prices) == "ollama/llama3.2:3b"
    assert judge_for("ollama/llama3.2:3b", DEMO, prices) in ("ollama/deepseek-r1:8b", "ollama/qwen3:4b")
    # Variantes (config base vs reglas ACE) heredan la familia del modelo base.
    assert judge_for("ollama/qwen3:4b?label=ace", DEMO, prices) == "ollama/llama3.2:3b"
    assert judge_for("ollama/llama3.2:3b?label=ace", DEMO, prices) != "ollama/llama3.2:3b"
    # deepseek-r1 nunca juzga a qwen3 (misma base) ni al revés.
    with pytest.raises(ValueError, match="otra familia"):
        judge_for("ollama/qwen3:4b", ["ollama/deepseek-r1:8b"], prices)
    with pytest.raises(ValueError, match="otra familia"):
        judge_for("ollama/deepseek-r1:8b?label=ace", ["ollama/qwen3:4b"], prices)
    # Override desde la metadata de Ollama.
    fams = {"ollama/llama3.2:3b": "qwen3"}
    with pytest.raises(ValueError, match="otra familia"):
        judge_for("ollama/qwen3:4b", DEMO, prices, fams)


def test_judge_never_same_family_property(prices: PriceTable) -> None:
    """Para todo candidato y todo subconjunto de jueces: otra familia o ValueError, nunca la misma."""
    checked = 0
    for candidate in CANDIDATES:
        for r in range(len(JUDGES) + 1):
            for subset in itertools.combinations(JUDGES, r):
                has_other = any(family(j) != family(candidate) for j in subset)
                try:
                    judge = judge_for(candidate, list(subset), prices)
                except ValueError:
                    assert not has_other or not subset
                    continue
                assert family(judge) != family(candidate)
                if subset:
                    assert judge in subset
                checked += 1
    assert checked > 300


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"razon": "correcta", "puntaje": 5}', (5, "correcta")),
        ('```json\n{"razon": "falta dato", "puntaje": 2}\n```', (2, "falta dato")),
        ('Mi análisis: {"razon": "ok", "puntaje": "4"} fin.', (4, "ok")),
        ('{"razon": "x", "puntaje": 3.0}', (3, "x")),
        ('{"razon": "dice "Lima" bien", "puntaje": 4}', (4, 'dice "Lima" bien')),
        ('{"reason": "en inglés", "score": 1}', (1, "en inglés")),
    ],
)
def test_parse_score_robust(text: str, expected: tuple[int, str]) -> None:
    assert parse_score(text) == expected


@pytest.mark.parametrize("text", ["", "sin json", '{"razon": "x", "puntaje": 7}', '{"puntaje": true}', "[1, 2]"])
def test_parse_score_rejects(text: str) -> None:
    assert parse_score(text) is None


def test_parse_winner() -> None:
    assert parse_winner('{"razon": "r", "ganador": "1"}') == "1"
    assert parse_winner('```json\n{"razon": "r", "ganador": 2}\n```') == "2"
    assert parse_winner('{"razon": "r", "ganador": "empate"}') == "tie"
    assert parse_winner("no sé") is None


async def test_score_retries_once_then_parses(prices: PriceTable) -> None:
    provider = ScriptedProvider(
        [ScriptedTurn(text="no es json"), ScriptedTurn(text='{"razon": "bien", "puntaje": 5}')], name="gemini"
    )
    judge = LLMJudge(provider, "gemini-3.5-flash-lite", prices)
    verdict = await judge.score(_task(), "Lima")
    assert verdict is not None
    assert verdict.raw_score == 5
    assert verdict.score == 1.0
    assert verdict.judge_source == "synthetic"
    assert verdict.cost_usd is not None
    assert verdict.cost_usd > 0
    assert len(provider.requests) == 2
    first, second = provider.requests
    assert first.tools == ()
    prompt = first.messages[0]
    assert isinstance(prompt, UserMessage)
    assert "Debe decir la capital correcta." in prompt.text
    assert prompt.text.index('"razon"') < prompt.text.index('"puntaje"')
    retry = second.messages[0]
    assert isinstance(retry, UserMessage)
    assert "IMPORTANTE" in retry.text


async def test_score_none_after_two_bad_outputs(prices: PriceTable) -> None:
    provider = ScriptedProvider([ScriptedTurn(text="nada"), ScriptedTurn(text="tampoco")], name="gemini")
    judge = LLMJudge(provider, "gemini-3.5-flash-lite", prices)
    assert await judge.score(_task(), "Lima") is None
    verdict, error = await LLMJudge(
        ScriptedProvider([ScriptedTurn(text="x"), ScriptedTurn(text="y")]), "gemini-3.5-flash-lite", prices
    ).score_detail(_task(), "Lima")
    assert verdict is None
    assert error is not None
    assert "reintento" in error


async def test_score_maps_raw_to_unit(prices: PriceTable) -> None:
    provider = ScriptedProvider([ScriptedTurn(text='{"razon": "a medias", "puntaje": 3}')])
    verdict = await LLMJudge(provider, "claude-haiku-5-5", prices).score(_task(), "Arequipa")
    assert verdict is not None
    assert verdict.score == 0.5


def _response(text: str) -> ProviderResponse:
    return ProviderResponse(
        assistant=AssistantMessage(text=text),
        usage=Usage(tokens_in=10, tokens_out=5),
        finish_reason="stop",
        raw_finish_reason="stop",
        t_start=0.0,
        t_first_token=0.1,
        t_end=0.2,
    )


class PositionalJudge:
    """Juez con sesgo de posición puro: siempre elige la primera respuesta."""

    name = "gemini"

    def __init__(self) -> None:
        self.requests: list[GenerateRequest] = []

    def source_for(self, model: str) -> str:
        return "synthetic"

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        self.requests.append(request)
        return _response('{"razon": "la primera", "ganador": "1"}')


class ContentJudge(PositionalJudge):
    """Juez consistente: elige la respuesta que contiene ``BUENA`` sin importar el orden."""

    async def generate(self, request: GenerateRequest) -> ProviderResponse:
        self.requests.append(request)
        msg = request.messages[0]
        assert isinstance(msg, UserMessage)
        first = msg.text.split("## Respuesta 2")[0].split("## Respuesta 1")[1]
        winner = "1" if "BUENA" in first else "2"
        return _response(f'{{"razon": "contenido", "ganador": "{winner}"}}')


async def test_compare_positional_bias_becomes_tie(prices: PriceTable) -> None:
    provider = PositionalJudge()
    judge = LLMJudge(provider, "gemini-3.5-flash-lite", prices)
    verdict = await judge.compare(_task(), "resp A", "resp B", model_a="ma", model_b="mb", seed=0)
    assert verdict.winner_ab == "a"
    assert verdict.winner_ba == "b"  # traducido a etiquetas originales
    assert verdict.inconsistent
    assert verdict.final == "tie"
    assert len(provider.requests) == 2


async def test_compare_consistent_and_order_follows_seed(prices: PriceTable) -> None:
    provider = ContentJudge()
    judge = LLMJudge(provider, "gemini-3.5-flash-lite", prices)
    verdict = await judge.compare(_task(), "mala", "BUENA", model_a="ma", model_b="mb", seed=3)
    assert (verdict.winner_ab, verdict.winner_ba, verdict.final, verdict.inconsistent) == ("b", "b", "b", False)
    first_msg = provider.requests[0].messages[0]
    assert isinstance(first_msg, UserMessage)
    shown_first = first_msg.text.split("## Respuesta 1")[1].split("## Respuesta 2")[0]
    assert ("mala" in shown_first) == (verdict.first_order == "ab")

    # Determinista por (seed, task.id) y con los dos órdenes presentes en la muestra.
    orders: set[str] = set()
    for i in range(20):
        a = await judge.compare(_task(f"t{i}"), "x", "BUENA", model_a="ma", model_b="mb", seed=7)
        b = await judge.compare(_task(f"t{i}"), "x", "BUENA", model_a="ma", model_b="mb", seed=7)
        assert a.first_order == b.first_order
        orders.add(a.first_order)
    assert orders == {"ab", "ba"}

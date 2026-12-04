"""Carga ``pricing.toml`` y calcula el costo en USD de un paso."""

from __future__ import annotations

import datetime as dt
import os
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from arena.providers.base import Usage

PER_TOKENS = 1_000_000
PRICING_ENV = "ARENA_PRICING"
OLLAMA_PREFIX = "ollama/"


@dataclass(frozen=True)
class Rates:
    input: float
    output: float
    cache_read: float | None
    cache_write: float | None


@dataclass(frozen=True)
class Tier:
    above_prompt_tokens: int
    input: float
    output: float


@dataclass(frozen=True)
class Period:
    start: dt.date
    input: float
    output: float


@dataclass(frozen=True)
class ModelPrice:
    model: str
    provider: str
    base: Rates
    source: str
    checked: str
    verified: bool
    notes: str = ""
    tiers: tuple[Tier, ...] = ()
    periods: tuple[Period, ...] = ()

    def rates_for(self, prompt_tokens: int, on: dt.date) -> Rates:
        rates = self.base
        for period in sorted(self.periods, key=lambda p: p.start):
            if on >= period.start:
                rates = _scaled(rates, period.input, period.output)
        for tier in sorted(self.tiers, key=lambda t: t.above_prompt_tokens):
            if prompt_tokens > tier.above_prompt_tokens:
                rates = _scaled(rates, tier.input, tier.output)
        return rates


def _scaled(rates: Rates, new_input: float, new_output: float) -> Rates:
    factor = new_input / rates.input if rates.input else 1.0
    return Rates(
        input=new_input,
        output=new_output,
        cache_read=None if rates.cache_read is None else rates.cache_read * factor,
        cache_write=None if rates.cache_write is None else rates.cache_write * factor,
    )


@dataclass(frozen=True)
class Cost:
    usd: float
    verified: bool


@dataclass
class PriceTable:
    models: dict[str, ModelPrice] = field(default_factory=dict[str, ModelPrice])
    checked: str = ""

    def get(self, model: str) -> ModelPrice | None:
        return self.models.get(model)

    def provider_for(self, model: str) -> str:
        if model.startswith(OLLAMA_PREFIX):
            return "ollama"
        price = self.models.get(model)
        if price is None:
            known = ", ".join(sorted(self.models))
            raise KeyError(f"modelo desconocido: {model}. Conocidos: {known}")
        return price.provider

    def cost(self, model: str, usage: Usage, on: dt.date | None = None) -> Cost | None:
        """Costo de un paso. ``None`` si el modelo no está en la tabla. Ollama local cuesta 0."""
        if model.startswith(OLLAMA_PREFIX):
            return Cost(usd=0.0, verified=True)
        price = self.models.get(model)
        if price is None:
            return None
        rates = price.rates_for(usage.prompt_total, on or dt.date.today())
        cache_read = rates.cache_read if rates.cache_read is not None else rates.input
        cache_write = rates.cache_write if rates.cache_write is not None else rates.input
        usd = (
            usage.tokens_in * rates.input
            + usage.cache_read * cache_read
            + usage.cache_write * cache_write
            + usage.tokens_out * rates.output
        ) / PER_TOKENS
        verified = price.verified and (
            (usage.cache_read == 0 or rates.cache_read is not None)
            and (usage.cache_write == 0 or rates.cache_write is not None)
        )
        return Cost(usd=round(usd, 10), verified=verified)


def _parse_model(name: str, raw: dict[str, Any]) -> ModelPrice:
    tiers = tuple(
        Tier(int(t["above_prompt_tokens"]), float(t["input"]), float(t["output"])) for t in raw.get("tiers", [])
    )
    periods = tuple(
        Period(dt.date.fromisoformat(str(p["from"])), float(p["input"]), float(p["output"]))
        for p in raw.get("periods", [])
    )
    cache_read = raw.get("cache_read")
    cache_write = raw.get("cache_write")
    return ModelPrice(
        model=name,
        provider=str(raw["provider"]),
        base=Rates(
            input=float(raw["input"]),
            output=float(raw["output"]),
            cache_read=None if cache_read is None else float(cache_read),
            cache_write=None if cache_write is None else float(cache_write),
        ),
        source=str(raw["source"]),
        checked=str(raw["checked"]),
        verified=bool(raw.get("verified", False)),
        notes=str(raw.get("notes", "")),
        tiers=tiers,
        periods=periods,
    )


def parse_pricing(text: str) -> PriceTable:
    data = tomllib.loads(text)
    models_raw: dict[str, Any] = data.get("models", {})
    models = {name: _parse_model(name, raw) for name, raw in models_raw.items()}
    meta: dict[str, Any] = data.get("meta", {})
    return PriceTable(models=models, checked=str(meta.get("checked", "")))


def load_pricing(path: str | Path | None = None) -> PriceTable:
    """Carga la tabla: argumento, luego ``$ARENA_PRICING``, luego la incluida en el paquete."""
    chosen = path or os.environ.get(PRICING_ENV)
    if chosen:
        return parse_pricing(Path(chosen).read_text(encoding="utf-8"))
    text = resources.files("arena.data").joinpath("pricing.toml").read_text(encoding="utf-8")
    return parse_pricing(text)

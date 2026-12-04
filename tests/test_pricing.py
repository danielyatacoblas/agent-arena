from __future__ import annotations

import datetime as dt

import pytest

from arena.providers.base import Usage
from arena.providers.pricing import PriceTable, parse_pricing

DAY = dt.date(2026, 12, 3)


def test_bundled_table_has_sources_and_providers(prices: PriceTable) -> None:
    assert prices.checked == "2026-12-03"
    providers = {p.provider for p in prices.models.values()}
    assert providers == {"claude", "gemini", "deepseek-vertex"}
    for price in prices.models.values():
        assert price.source.startswith("https://")
        assert price.checked
    assert prices.provider_for("deepseek-v4.1-flash-maas") == "deepseek-vertex"


def test_haiku_cost_with_cache(prices: PriceTable) -> None:
    # 30K de prompt: por debajo del tramo de 100K.
    usage = Usage(tokens_in=10_000, cache_read=10_000, cache_write=10_000, tokens_out=10_000)
    cost = prices.cost("claude-haiku-5-5", usage, on=DAY)
    assert cost is not None
    assert cost.usd == pytest.approx((0.10 + 0.01 + 0.125 + 0.50) / 100)
    assert cost.verified


def test_haiku_long_prompt_tier(prices: PriceTable) -> None:
    usage = Usage(tokens_in=150_000, tokens_out=1_000)
    cost = prices.cost("claude-haiku-5-5", usage, on=DAY)
    assert cost is not None
    assert cost.usd == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)


def test_gemini_flash_period_changes_in_2027(prices: PriceTable) -> None:
    usage = Usage(tokens_in=1_000_000, tokens_out=1_000_000)
    before = prices.cost("gemini-3.8-flash", usage, on=dt.date(2026, 12, 31))
    after = prices.cost("gemini-3.8-flash", usage, on=dt.date(2027, 1, 1))
    assert before is not None
    assert after is not None
    assert before.usd == pytest.approx(0.75 + 3.75)
    assert after.usd == pytest.approx(1.50 + 7.50)
    assert not before.verified


def test_unknown_model(prices: PriceTable) -> None:
    assert prices.cost("modelo-x", Usage(tokens_in=1)) is None
    with pytest.raises(KeyError):
        prices.provider_for("modelo-x")


def test_missing_cache_price_charges_input_and_flags_unverified() -> None:
    table = parse_pricing(
        """
        [models.m]
        provider = "claude"
        input = 1.0
        output = 2.0
        source = "https://example.test"
        checked = "2026-12-03"
        verified = true
        """
    )
    plain = table.cost("m", Usage(tokens_in=1_000_000), on=DAY)
    cached = table.cost("m", Usage(cache_read=1_000_000), on=DAY)
    assert plain is not None
    assert cached is not None
    assert plain.verified
    assert cached.usd == pytest.approx(1.0)
    assert not cached.verified


def test_load_from_env(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from arena.providers.pricing import load_pricing

    path = Path(str(tmp_path)) / "p.toml"
    path.write_text(
        '[models.z]\nprovider="gemini"\ninput=1\noutput=1\nsource="https://x.test"\nchecked="2026-01-01"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ARENA_PRICING", str(path))
    assert list(load_pricing().models) == ["z"]

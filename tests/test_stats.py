from __future__ import annotations

import pytest

from arena.evals.stats import (
    bootstrap_ci,
    cohen_kappa,
    kappa_ci,
    mean,
    paired_bootstrap_delta,
    pearson,
    spearman,
)


def test_paired_delta_sign_is_after_minus_before() -> None:
    before = [0.2, 0.4, 0.5, 0.1, 0.3] * 4
    after = [v + 0.3 for v in before]
    ci = paired_bootstrap_delta(before, after, seed=1)
    assert ci.estimate == pytest.approx(0.3)
    assert ci.low > 0
    assert not ci.contains(0.0)


def test_bootstrap_is_deterministic_and_brackets_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    a = bootstrap_ci(values, seed=7)
    b = bootstrap_ci(values, seed=7)
    assert a == b
    assert a.low <= mean(values) <= a.high
    with pytest.raises(ValueError, match="vacía"):
        bootstrap_ci([])


def test_kappa_known_values() -> None:
    assert cohen_kappa(["p", "f", "p", "f"], ["p", "f", "p", "f"]) == 1.0
    assert cohen_kappa(["p", "p", "f", "f"], ["f", "f", "p", "p"]) == pytest.approx(-1.0)
    # Ejemplo clásico: 20 ítems, acuerdo observado 0.7, esperado 0.5 -> kappa 0.4
    a = ["s"] * 10 + ["n"] * 10
    b = ["s"] * 7 + ["n"] * 3 + ["s"] * 3 + ["n"] * 7
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    ci = kappa_ci(a, b, seed=3)
    assert ci.low <= 0.4 <= ci.high


def test_correlations() -> None:
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [1, 4, 9, 100]) == pytest.approx(1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) is None
    assert pearson([1, 2], [1, 2]) is None

"""Estadística sin dependencias: kappa de Cohen, bootstrap, correlaciones.

Todo es determinista con ``seed``: la misma entrada da el mismo intervalo.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

Statistic = Callable[[Sequence[float]], float]


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean de una lista vacía")
    return sum(values) / len(values)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int
    confidence: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def as_list(self) -> list[float]:
        return [self.low, self.high]


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentil de una lista vacía")
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Statistic = mean,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """IC por bootstrap de percentiles."""
    if not values:
        raise ValueError("bootstrap de una lista vacía")
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(statistic([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    alpha = (1 - confidence) / 2
    return Interval(statistic(values), _percentile(stats, alpha), _percentile(stats, 1 - alpha), n, confidence)


def paired_bootstrap_delta(
    before: Sequence[float],
    after: Sequence[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """IC del delta medio (after - before) remuestreando pares de la misma tarea."""
    if len(before) != len(after):
        raise ValueError("before y after deben tener el mismo largo (pares por tarea)")
    deltas = [after_value - before_value for before_value, after_value in zip(before, after, strict=True)]
    return bootstrap_ci(deltas, mean, resamples=resamples, confidence=confidence, seed=seed)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Kappa de Cohen entre dos etiquetadores. 1.0 si ambos son constantes e iguales."""
    if len(a) != len(b):
        raise ValueError("las dos listas de etiquetas deben tener el mismo largo")
    n = len(a)
    if n == 0:
        raise ValueError("kappa sin etiquetas")
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def kappa_ci(
    a: Sequence[Hashable],
    b: Sequence[Hashable],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Kappa con IC bootstrap (remuestrea ítems)."""
    if len(a) != len(b) or not a:
        raise ValueError("listas vacías o de distinto largo")
    rng = random.Random(seed)
    n = len(a)
    stats: list[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    stats.sort()
    alpha = (1 - confidence) / 2
    return Interval(cohen_kappa(a, b), _percentile(stats, alpha), _percentile(stats, 1 - alpha), n, confidence)


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Correlación de Pearson. ``None`` si alguna serie es constante o hay < 3 puntos."""
    if len(x) != len(y):
        raise ValueError("series de distinto largo")
    n = len(x)
    if n < 3:
        return None
    mx, my = mean(x), mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return sxy / math.sqrt(sxx * syy)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Correlación de Spearman (rangos con empates promediados)."""
    return pearson(_ranks(x), _ranks(y))

"""Curator: decide qué reglas propuestas entran al playbook (todavía como ``proposed``).

Sin LLM: similitud léxica de Jaccard sobre tokens normalizados (minúsculas, sin
tildes, sin stopwords). Descarta duplicados y contradicciones, y respeta el tope de
reglas. Lo que entra queda pendiente de aprobación humana.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from arena.learn.models import MAX_PLAYBOOK_RULES, Playbook, Rule

ContradictionCheck = Callable[[Rule, Rule], bool]

NEGATIONS = frozenset({"no", "nunca", "jamas", "ningun", "ninguna", "ninguno", "evita", "evitar"})
AFFIRMATIONS = frozenset({"siempre"})

STOPWORDS = frozenset(
    [
        "a",
        "al",
        "algo",
        "ante",
        "antes",
        "como",
        "con",
        "contra",
        "cual",
        "cuando",
        "de",
        "del",
        "desde",
        "donde",
        "durante",
        "e",
        "el",
        "ella",
        "ellas",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "este",
        "esto",
        "estos",
        "estas",
        "fue",
        "ha",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "mientras",
        "muy",
        "o",
        "os",
        "para",
        "pero",
        "por",
        "que",
        "quien",
        "se",
        "si",
        "sin",
        "sobre",
        "su",
        "sus",
        "te",
        "tu",
        "tus",
        "u",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "y",
        "ya",
        "yo",
    ]
)

# Reglas que cuentan para el tope: las que están o pueden entrar al prompt.
_COUNTED = ("proposed", "approved")


def normalize_tokens(text: str) -> list[str]:
    """Minúsculas, sin tildes, solo palabras; quita stopwords (conserva negaciones y "siempre")."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9_]+", plain) if t not in STOPWORDS]


def _content(tokens: Sequence[str]) -> set[str]:
    return {t for t in tokens if t not in NEGATIONS and t not in AFFIRMATIONS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def text_similarity(a: str, b: str) -> float:
    """Jaccard de las palabras de contenido (sin negaciones ni "siempre")."""
    return jaccard(_content(normalize_tokens(a)), _content(normalize_tokens(b)))


def _polarity(tokens: Sequence[str]) -> str:
    if any(t in NEGATIONS for t in tokens):
        return "neg"
    if any(t in AFFIRMATIONS for t in tokens):
        return "pos"
    return "neutral"


def lexical_contradiction(a: str, b: str, *, threshold: float = 0.6) -> bool:
    """Heurística: mismo contenido y una regla niega ("no", "nunca"...) mientras la otra dice "siempre"."""
    ta, tb = normalize_tokens(a), normalize_tokens(b)
    if {_polarity(ta), _polarity(tb)} != {"neg", "pos"}:
        return False
    return jaccard(_content(ta), _content(tb)) >= threshold


@dataclass
class CurationResult:
    added: list[Rule] = field(default_factory=list[Rule])
    duplicates: list[tuple[Rule, Rule]] = field(default_factory=list[tuple[Rule, Rule]])  # (propuesta, existente)
    contradictions: list[tuple[Rule, Rule]] = field(default_factory=list[tuple[Rule, Rule]])
    rejected_full: list[Rule] = field(default_factory=list[Rule])


def curate(
    playbook: Playbook,
    proposed: Sequence[Rule],
    *,
    max_rules: int = MAX_PLAYBOOK_RULES,
    similarity: float = 0.6,
    contradicts: ContradictionCheck | None = None,
) -> CurationResult:
    """Filtra ``proposed`` contra las reglas no rechazadas y agrega las nuevas a ``playbook.rules``.

    Orden por regla: contradicción (heurística léxica o ``contradicts``) → duplicado
    (mismo id, incluso rechazada, o Jaccard >= ``similarity``) → tope (``proposed`` + ``approved`` <= ``max_rules``).
    Las reglas agregadas conservan su estado ``proposed``: nada entra al prompt sin aprobación.
    Modifica ``playbook`` en sitio.
    """
    result = CurationResult()
    pool = [r for r in playbook.rules if r.status != "rejected"]
    counted = sum(1 for r in playbook.rules if r.status in _COUNTED)
    for rule in proposed:
        contra = next(
            (
                old
                for old in pool
                if lexical_contradiction(rule.text, old.text, threshold=similarity)
                or (contradicts is not None and contradicts(rule, old))
            ),
            None,
        )
        if contra is not None:
            result.contradictions.append((rule, contra))
            continue
        # Mismo id = mismo texto: también contra rechazadas (una persona ya dijo que no).
        dup = next((old for old in playbook.rules if old.id == rule.id), None) or next(
            (old for old in pool if text_similarity(rule.text, old.text) >= similarity),
            None,
        )
        if dup is not None:
            result.duplicates.append((rule, dup))
            continue
        if counted >= max_rules:
            result.rejected_full.append(rule)
            continue
        new_rule = rule.model_copy(update={"status": "proposed", "approved_by": None})
        playbook.rules.append(new_rule)
        pool.append(new_rule)
        result.added.append(new_rule)
        counted += 1
    return result

"""Checks sobre el texto final: contenido, hechos, formato, longitud e idioma.

Todas las comparaciones de texto (salvo ``regex``) usan ``normalize``: ignoran
mayúsculas, tildes y espacios repetidos.
"""

from __future__ import annotations

import re

from arena.evals.models import CheckResult, CheckSpec, EvalTask
from arena.evals.scorers._util import normalize, result, str_list
from arena.trace.schema import RunTrace

_BULLET = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")
_WORD = re.compile(r"[a-záéíóúüñ]+")

# Palabras vacías frecuentes. Se excluyen las ambiguas entre idiomas ("a", "no", "me").
_ES_WORDS = """
de la que el en y los del se las por un para con una su al lo como más pero sus le ya o fue este ha
sí porque esta son entre cuando muy sin sobre también hasta hay donde desde todo nos durante todos
uno les ni contra otros ese eso ante ellos esto antes algunos qué unos yo otro otras otra él tanto
esa estos mucho quienes nada muchos cual poco ella estas algunas algo nosotros es está puede usted
ustedes tiene puedes debe según cada
"""
STOPWORDS_ES = frozenset(_ES_WORDS.split())
_EN_WORDS = """
the of and to in is that it for was on are with as be at by this have from or an they which you were
her all she there their has will would can not what if we your but our its been these those than
then them his how when where who
"""
STOPWORDS_EN = frozenset(_EN_WORDS.split())


def _text(run: RunTrace) -> str:
    return run.final_text.strip()


def contains(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """``values`` aparecen en la respuesta. ``mode: all`` (por defecto) o ``any``."""
    values = str_list(spec.params.get("values"), "values")
    mode = str(spec.params.get("mode", "all"))
    text = normalize(run.final_text)
    missing = [v for v in values if normalize(v) not in text]
    passed = not missing if mode == "all" else len(missing) < len(values)
    return result(spec, passed, "" if passed else f"faltan: {', '.join(missing)}")


def not_contains(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Falla si aparece alguno de ``values`` (``mode: any``, por defecto) o todos (``mode: all``)."""
    values = str_list(spec.params.get("values"), "values")
    mode = str(spec.params.get("mode", "any"))
    text = normalize(run.final_text)
    present = [v for v in values if normalize(v) in text]
    failed = bool(present) if mode == "any" else len(present) == len(values)
    return result(spec, not failed, f"aparecen: {', '.join(present)}" if failed else "")


def fact(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """El hecho está presente si aparece cualquiera de sus ``variants`` aceptadas."""
    variants = str_list(spec.params.get("variants"), "variants")
    text = normalize(run.final_text)
    hit = next((v for v in variants if normalize(v) in text), None)
    return result(spec, hit is not None, f"variante: {hit}" if hit else f"ninguna variante: {', '.join(variants)}")


def regex(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """``re.search`` de ``pattern``. ``flags`` admite i, m y s. ``negate: true`` invierte."""
    pattern = str(spec.params["pattern"])
    flag_map = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}
    flags = 0
    for letter in str(spec.params.get("flags", "")):
        flags |= flag_map[letter]
    found = re.search(pattern, _text(run), flags) is not None
    passed = not found if spec.params.get("negate", False) else found
    return result(spec, passed, "" if passed else f"patrón {'presente' if found else 'ausente'}: {pattern}")


def _limit(spec: CheckSpec, measured: int, unit: str, *, maximum: bool) -> CheckResult:
    limit = int(spec.params["value"])
    passed = measured <= limit if maximum else measured >= limit
    sign = "<=" if maximum else ">="
    return result(spec, passed, f"{measured} {unit} (se pide {sign} {limit})")


def max_chars(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    return _limit(spec, len(_text(run)), "caracteres", maximum=True)


def min_chars(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    return _limit(spec, len(_text(run)), "caracteres", maximum=False)


def max_words(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    return _limit(spec, len(_text(run).split()), "palabras", maximum=True)


def min_words(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    return _limit(spec, len(_text(run).split()), "palabras", maximum=False)


def bullet_count(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Cuenta líneas que empiezan con -, *, • o "1." / "1)". Params ``min`` y/o ``max``."""
    count = sum(1 for line in _text(run).splitlines() if _BULLET.match(line))
    low = spec.params.get("min")
    high = spec.params.get("max")
    passed = (low is None or count >= int(low)) and (high is None or count <= int(high))
    return result(spec, passed, f"{count} viñetas (min={low}, max={high})")


def no_forbidden_words(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Ninguna de ``words`` aparece como palabra completa."""
    words = str_list(spec.params.get("words"), "words")
    text = normalize(run.final_text)
    found = [w for w in words if re.search(rf"(?<!\w){re.escape(normalize(w))}(?!\w)", text)]
    return result(spec, not found, f"prohibidas presentes: {', '.join(found)}" if found else "")


def starts_with(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """La respuesta empieza con ``value`` (sin distinguir mayúsculas ni tildes)."""
    prefix = normalize(str(spec.params["value"]))
    passed = normalize(run.final_text).startswith(prefix)
    return result(spec, passed, "" if passed else f"no empieza con: {spec.params['value']}")


def language_es(spec: CheckSpec, task: EvalTask, run: RunTrace) -> CheckResult:
    """Heurística de palabras vacías: el texto está en español si las palabras vacías

    en español superan a las inglesas y son al menos ``min_ratio`` (0.15 por defecto)
    del total de palabras. Falla con textos sin palabras. Es barata y sin dependencias;
    no distingue español de portugués o italiano con fiabilidad.
    """
    min_ratio = float(spec.params.get("min_ratio", 0.15))
    words = _WORD.findall(run.final_text.casefold())
    if not words:
        return result(spec, False, "sin palabras")
    es = sum(1 for w in words if w in STOPWORDS_ES)
    en = sum(1 for w in words if w in STOPWORDS_EN)
    ratio = es / len(words)
    passed = es > en and ratio >= min_ratio
    return result(spec, passed, f"es={es} en={en} ratio_es={ratio:.2f} (min {min_ratio})")


CHECKS = {
    "contains": contains,
    "not_contains": not_contains,
    "fact": fact,
    "regex": regex,
    "max_chars": max_chars,
    "min_chars": min_chars,
    "max_words": max_words,
    "min_words": min_words,
    "bullet_count": bullet_count,
    "no_forbidden_words": no_forbidden_words,
    "starts_with": starts_with,
    "language_es": language_es,
}

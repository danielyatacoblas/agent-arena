"""BM25 propio (Okapi, k1=1.5, b=0.75) con un tokenizador simple para español."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import replace

from arena.rag.corpus import Chunk, Document, chunk_corpus

_TOKEN = re.compile(r"[a-z0-9]+")

_STOP_WORDS = """
a al algo como con cual cuales cuando de del desde donde e el ella en entre es esa ese eso esta este
esto hay la las le les lo los mas me mi mis muy ni no nos o para pero por que quien se si sin sobre
su sus te tu un una uno unos unas y ya yo puedo puede debo cuanto cuanta cuantos cuantas tengo tiene
hacer
"""
STOPWORDS = frozenset(_STOP_WORDS.split())


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin tildes, sin palabras vacías y con un recorte simple de plurales."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    tokens: list[str] = []
    for token in _TOKEN.findall(plain):
        if token in STOPWORDS:
            continue
        if len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25Retriever:
    """Índice BM25 en memoria sobre chunks. El título del documento se indexa con cada chunk."""

    def __init__(self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        titles = {d.id: d.title for d in documents}
        self.chunks = chunk_corpus(documents)
        self._tf = [Counter(tokenize(f"{titles[c.doc_id]} {c.text}")) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def score(self, query: str, index: int) -> float:
        tf = self._tf[index]
        norm = self.k1 * (1 - self.b + self.b * self._len[index] / self._avg) if self._avg else self.k1
        total = 0.0
        for term in tokenize(query):
            freq = tf.get(term, 0)
            if freq:
                total += self._idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return total

    def search(self, query: str, k: int) -> list[Chunk]:
        """Los ``k`` chunks con mayor puntaje (> 0). Empates: orden del corpus."""
        scored = [(self.score(query, i), i) for i in range(len(self.chunks))]
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [replace(self.chunks[i], score=round(s, 6)) for s, i in ranked[: max(k, 0)]]

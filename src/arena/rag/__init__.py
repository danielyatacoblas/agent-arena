"""Recuperación para la suite RAG: corpus local, BM25 propio y prompt aumentado con citas.

Un motor externo puede registrarse con el entry point ``arena.retrievers``: el objeto
cargado es un retriever (tiene ``search``) o una fábrica sin argumentos que lo crea.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import entry_points
from typing import Protocol, runtime_checkable

from arena.evals.suites import datasets_root
from arena.rag.bm25 import BM25Retriever, tokenize
from arena.rag.corpus import Chunk, Document, chunk_document, load_corpus

ENTRY_POINT_GROUP = "arena.retrievers"
MISSING_INFO = "La información no está en las fuentes."


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Chunk]: ...


def default_retriever() -> BM25Retriever:
    """BM25 sobre ``<datasets>/corpus``."""
    return BM25Retriever(load_corpus(datasets_root() / "corpus"))


def load_retriever(name: str = "bm25") -> Retriever:
    """``bm25`` es el integrado; otros nombres se buscan en el grupo ``arena.retrievers``."""
    if name == "bm25":
        return default_retriever()
    found = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
    if not found:
        available = ["bm25", *sorted(ep.name for ep in entry_points(group=ENTRY_POINT_GROUP))]
        raise ValueError(f"retriever desconocido: {name}. Disponibles: {', '.join(available)}")
    loaded: object = found[0].load()
    # Una clase también "tiene" search: se instancia como cualquier otra fábrica.
    if isinstance(loaded, type) or (not isinstance(loaded, Retriever) and callable(loaded)):
        loaded = loaded()
    if not isinstance(loaded, Retriever):
        raise TypeError(f"el entry point '{name}' no produce un retriever con search(query, k)")
    return loaded


def augment_prompt(prompt: str, chunks: Sequence[Chunk]) -> str:
    """Antepone las fuentes numeradas con su etiqueta ``[doc_id#n]`` y las reglas de citado."""
    if chunks:
        sources = "\n\n".join(f"{i}. [{c.id}]\n{c.text.strip()}" for i, c in enumerate(chunks, start=1))
    else:
        sources = "(no se recuperaron fuentes)"
    return (
        "Fuentes:\n\n"
        f"{sources}\n\n"
        "Instrucciones: responde solo con la información de las fuentes anteriores. "
        "Cita entre corchetes la etiqueta de cada fuente que uses, por ejemplo [" + _example(chunks) + "]. "
        f'Si la información no está en las fuentes, dilo con claridad ("{MISSING_INFO}") y no la inventes.\n\n'
        f"Pregunta: {prompt.strip()}"
    )


def _example(chunks: Sequence[Chunk]) -> str:
    return chunks[0].id if chunks else "documento#1"


__all__ = [
    "ENTRY_POINT_GROUP",
    "MISSING_INFO",
    "BM25Retriever",
    "Chunk",
    "Document",
    "Retriever",
    "augment_prompt",
    "chunk_document",
    "default_retriever",
    "load_corpus",
    "load_retriever",
    "tokenize",
]

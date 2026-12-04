from __future__ import annotations

from pathlib import Path

import pytest

from arena.evals.suites import load_suite
from arena.rag import (
    MISSING_INFO,
    BM25Retriever,
    Chunk,
    Document,
    Retriever,
    augment_prompt,
    chunk_document,
    default_retriever,
    load_corpus,
    load_retriever,
    tokenize,
)


@pytest.fixture(scope="module")
def retriever() -> BM25Retriever:
    return default_retriever()


def test_tokenize_spanish() -> None:
    assert tokenize("¿Cuál es el HORARIO de la Biblioteca?") == ["horario", "biblioteca"]
    assert tokenize("Licencias de funcionamiento") == tokenize("licencia funcionamiento")
    assert tokenize("niño, ñandú") == ["nino", "nandu"]


def test_load_corpus_skips_license_and_reads_titles() -> None:
    from arena.evals.suites import datasets_root

    docs = load_corpus(datasets_root() / "corpus")
    ids = [d.id for d in docs]
    assert 8 <= len(docs) <= 12
    assert ids == sorted(ids)
    assert "LICENSE" not in ids
    assert all(d.title and not d.text.startswith("# ") for d in docs)
    licencia = (datasets_root() / "corpus" / "LICENSE.md").read_text(encoding="utf-8")
    assert "CC0" in licencia


def test_chunking_by_paragraph(tmp_path: Path) -> None:
    (tmp_path / "faq.md").write_text(
        "# FAQ\n\nPrimer párrafo.\n\n## Sección\n\nSegundo\npárrafo.\n\n## Final suelto\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("no es documento", encoding="utf-8")
    docs = load_corpus(tmp_path)
    assert docs == [
        Document(id="faq", title="FAQ", text="Primer párrafo.\n\n## Sección\n\nSegundo\npárrafo.\n\n## Final suelto")
    ]
    chunks = chunk_document(docs[0])
    assert [c.id for c in chunks] == ["faq#1", "faq#2", "faq#3"]
    assert chunks[1].text == "Sección\nSegundo\npárrafo."
    assert chunks[2].text == "Final suelto"


@pytest.mark.parametrize(
    ("query", "chunk_id"),
    [
        ("horario de la biblioteca", "biblioteca-municipal#1"),
        ("multa por estacionar en la ciclovía", "bicicletas-ciclovias#4"),
        ("descuento por pronto pago de arbitrios", "arbitrios-predial#3"),
        ("cuánto cuesta casarse fuera del local municipal", "registro-civil#1"),
        ("esterilización de mascotas", "mascotas-parques#5"),
    ],
)
def test_bm25_ranks_right_chunk_first(retriever: BM25Retriever, query: str, chunk_id: str) -> None:
    hits = retriever.search(query, 3)
    assert hits[0].id == chunk_id
    assert hits[0].score >= hits[-1].score > 0


def test_bm25_finds_source_for_every_answerable_rag_task(retriever: BM25Retriever) -> None:
    for task in load_suite("rag").tasks:
        sources = [t.split(":", 1)[1] for t in task.tags if t.startswith("fuente:")]
        if not sources:
            continue
        k = task.retrieval.k if task.retrieval else 3
        query = task.retrieval.query if task.retrieval and task.retrieval.query else task.prompt
        assert sources[0] in {c.doc_id for c in retriever.search(query, k)}, task.id


def test_bm25_edge_cases(retriever: BM25Retriever) -> None:
    assert retriever.search("de la que", 3) == []  # solo palabras vacías
    assert retriever.search("biblioteca", 0) == []
    assert len(retriever.search("valle claro", 50)) <= 50
    empty = BM25Retriever([])
    assert empty.search("algo", 3) == []
    first = retriever.search("licencia de funcionamiento", 5)
    assert first == retriever.search("licencia de funcionamiento", 5)  # determinista


def test_augment_prompt_format() -> None:
    chunks = [
        Chunk(id="biblioteca-municipal#1", doc_id="biblioteca-municipal", text="Abre de 10:00 a 19:00.", score=2.0),
        Chunk(id="atencion-ciudadana#1", doc_id="atencion-ciudadana", text="Sede en Av. Los Sauces 450.", score=1.0),
    ]
    prompt = augment_prompt("¿A qué hora abre la biblioteca?", chunks)
    assert prompt.startswith("Fuentes:")
    assert "1. [biblioteca-municipal#1]\nAbre de 10:00 a 19:00." in prompt
    assert "2. [atencion-ciudadana#1]" in prompt
    assert "Cita entre corchetes" in prompt
    assert MISSING_INFO in prompt
    assert prompt.endswith("Pregunta: ¿A qué hora abre la biblioteca?")
    assert "(no se recuperaron fuentes)" in augment_prompt("x", [])


def test_load_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    builtin = load_retriever()
    assert isinstance(builtin, BM25Retriever)
    assert isinstance(builtin, Retriever)
    with pytest.raises(ValueError, match="desconocido"):
        load_retriever("no-existe")

    class FakeRetriever:
        def search(self, query: str, k: int) -> list[Chunk]:
            return [Chunk(id="x#1", doc_id="x", text=query)][:k]

    class FakeEntryPoint:
        name = "externo"

        def load(self) -> object:
            return FakeRetriever  # una fábrica: la clase se llama sin argumentos

    monkeypatch.setattr("arena.rag.entry_points", lambda group: [FakeEntryPoint()])
    external = load_retriever("externo")
    assert external.search("hola", 1)[0].text == "hola"

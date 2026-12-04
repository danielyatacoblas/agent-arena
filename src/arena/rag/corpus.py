"""Corpus de documentos markdown y troceo por párrafo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Archivos del directorio del corpus que no son documentos.
SKIP_FILES = frozenset({"license.md", "readme.md"})


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>#<n>", n desde 1
    doc_id: str
    text: str
    score: float = 0.0


def load_corpus(directory: str | Path) -> list[Document]:
    """Lee los ``*.md`` del directorio en orden alfabético. El id es el nombre sin extensión.

    El título es el primer encabezado ``# ``; el texto es el resto del archivo.
    """
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("*.md")):
        if path.name.lower() in SKIP_FILES:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        title = path.stem
        body = lines
        for index, line in enumerate(lines):
            if line.startswith("# "):
                title = line[2:].strip()
                body = lines[:index] + lines[index + 1 :]
                break
        docs.append(Document(id=path.stem, title=title, text="\n".join(body).strip()))
    return docs


def chunk_document(doc: Document) -> list[Chunk]:
    """Un chunk por párrafo (separados por líneas en blanco).

    Un párrafo que es solo un encabezado (``## ...``) se une al párrafo siguiente.
    """
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    chunks: list[Chunk] = []
    pending: list[str] = []
    for paragraph in paragraphs:
        if all(line.lstrip().startswith("#") for line in paragraph.splitlines()):
            pending.append(paragraph.lstrip("#").strip())
            continue
        text = "\n".join([*pending, paragraph])
        pending = []
        chunks.append(Chunk(id=f"{doc.id}#{len(chunks) + 1}", doc_id=doc.id, text=text))
    if pending:
        chunks.append(Chunk(id=f"{doc.id}#{len(chunks) + 1}", doc_id=doc.id, text="\n".join(pending)))
    return chunks


def chunk_corpus(docs: list[Document]) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc)]

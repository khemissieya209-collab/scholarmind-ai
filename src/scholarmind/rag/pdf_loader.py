"""PDF ingestion and scientific metadata extraction using PyMuPDF and LangChain."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class ExtractedDocument:
    """Represents a parsed PDF file with page chunks and detected scientific metadata."""

    doc_id: str
    filename: str
    title: str
    num_pages: int
    chunks: list[Document]
    abstract_preview: str


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 fingerprint of a file for deduplicated indexing."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _extract_title_and_abstract(first_page_text: str, fallback_name: str) -> tuple[str, str]:
    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
    title = fallback_name
    for line in lines[:6]:
        if len(line) >= 12 and not line.lower().startswith(("arxiv:", "http", "doi:")):
            title = line[:160]
            break

    abstract = ""
    match = re.search(
        r"(?:abstract|résumé)\s*[:.\-]?\s*(.+?)(?:\n\s*(?:1\.|introduction|keywords|mots[- ]clés))",
        first_page_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        abstract = " ".join(match.group(1).split())[:500]
    elif lines:
        abstract = " ".join(lines[1:6])[:400]
    return title, abstract


def load_and_chunk_pdf(
    file_path: str | Path,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> ExtractedDocument:
    """Load a PDF file page by page and split into overlapping LangChain Documents."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF introuvable : {path}")

    doc_id = compute_file_hash(path)
    raw_pages: list[Document] = []
    first_page_text = ""

    with fitz.open(path) as pdf:
        num_pages = len(pdf)
        for page_index in range(num_pages):
            text = pdf[page_index].get_text("text").strip()
            if page_index == 0:
                first_page_text = text
            if not text:
                continue
            raw_pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "doc_id": doc_id,
                        "source": path.name,
                        "file_path": str(path),
                        "page": page_index + 1,
                        "total_pages": num_pages,
                    },
                )
            )

    title, abstract_preview = _extract_title_and_abstract(first_page_text, path.stem)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_pages)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["title"] = title

    return ExtractedDocument(
        doc_id=doc_id,
        filename=path.name,
        title=title,
        num_pages=num_pages,
        chunks=chunks,
        abstract_preview=abstract_preview,
    )

"""Persistent Vector Store supporting dense LLM embeddings and local TF-IDF cosine retrieval."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scholarmind.config import Settings, get_settings
from scholarmind.llm.provider import is_ollama_running
from scholarmind.rag.pdf_loader import ExtractedDocument, load_and_chunk_pdf

logger = logging.getLogger(__name__)


@dataclass
class IndexedDocumentInfo:
    """Summary metadata for one indexed PDF in the vector store."""

    doc_id: str
    filename: str
    title: str
    num_pages: int
    num_chunks: int
    abstract_preview: str


class HybridPersistentVectorStore:
    """Disk-persisted vector store with dual dense-embedding and TF-IDF cosine search."""

    def __init__(self, store_dir: str | Path, settings: Settings | None = None) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings or get_settings()
        self.index_file = self.store_dir / "index.json"
        self.docs: dict[str, dict[str, Any]] = {}
        self.chunks: list[dict[str, Any]] = []
        self._dense_embeddings: np.ndarray | None = None
        self._embedding_backend: str = "tfidf"
        self._load()

    def _load(self) -> None:
        if not self.index_file.exists():
            return
        try:
            payload = json.loads(self.index_file.read_text(encoding="utf-8"))
            self.docs = payload.get("docs", {})
            self.chunks = payload.get("chunks", [])
            self._embedding_backend = payload.get("embedding_backend", "tfidf")
            emb_path = self.store_dir / "dense_embeddings.npy"
            if emb_path.exists() and self.chunks:
                loaded = np.load(emb_path)
                if len(loaded) == len(self.chunks):
                    self._dense_embeddings = loaded
        except Exception as exc:
            logger.warning("Could not load vector store from %s: %s", self.index_file, exc)
            self.docs = {}
            self.chunks = []
            self._dense_embeddings = None

    def _save(self) -> None:
        payload = {
            "docs": self.docs,
            "chunks": self.chunks,
            "embedding_backend": self._embedding_backend,
        }
        self.index_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        emb_path = self.store_dir / "dense_embeddings.npy"
        if self._dense_embeddings is not None and len(self._dense_embeddings) == len(self.chunks):
            np.save(emb_path, self._dense_embeddings)
        elif emb_path.exists():
            emb_path.unlink()

    def _get_dense_embedder(self):
        mode = self.settings.scholarmind_llm_provider.lower().strip()
        if mode in ("auto", "ollama") and is_ollama_running(self.settings.ollama_base_url):
            try:
                from langchain_ollama import OllamaEmbeddings

                return (
                    OllamaEmbeddings(
                        model=self.settings.ollama_embed_model,
                        base_url=self.settings.ollama_base_url,
                    ),
                    f"ollama:{self.settings.ollama_embed_model}",
                )
            except Exception as exc:
                logger.warning("Ollama embeddings unavailable: %s", exc)

        if mode in ("auto", "openai") and self.settings.openai_api_key.strip():
            try:
                from langchain_openai import OpenAIEmbeddings

                return (
                    OpenAIEmbeddings(
                        model=self.settings.openai_embed_model,
                        api_key=self.settings.openai_api_key,
                        base_url=self.settings.openai_base_url,
                    ),
                    f"openai:{self.settings.openai_embed_model}",
                )
            except Exception as exc:
                logger.warning("OpenAI embeddings unavailable: %s", exc)

        return None, "tfidf"

    def ingest_pdf(self, file_path: str | Path, force: bool = False) -> IndexedDocumentInfo:
        """Parse, chunk, and index a PDF file into the vector store."""
        extracted: ExtractedDocument = load_and_chunk_pdf(file_path)
        if extracted.doc_id in self.docs and not force:
            existing = self.docs[extracted.doc_id]
            return IndexedDocumentInfo(**existing)

        if extracted.doc_id in self.docs and force:
            self.delete_document(extracted.doc_id)

        new_chunk_records = [
            {
                "content": chunk.page_content,
                "metadata": chunk.metadata,
            }
            for chunk in extracted.chunks
        ]

        embedder, backend_name = self._get_dense_embedder()
        if embedder is not None and new_chunk_records:
            try:
                vectors = np.asarray(
                    embedder.embed_documents([c["content"] for c in new_chunk_records]),
                    dtype=np.float32,
                )
                if self._dense_embeddings is None or self._embedding_backend != backend_name:
                    # Re-embed all chunks uniformly if backend changed
                    all_texts = [c["content"] for c in self.chunks] + [c["content"] for c in new_chunk_records]
                    self._dense_embeddings = np.asarray(embedder.embed_documents(all_texts), dtype=np.float32)
                else:
                    self._dense_embeddings = np.vstack([self._dense_embeddings, vectors])
                self._embedding_backend = backend_name
            except Exception as exc:
                logger.warning("Dense embedding failed, falling back to TF-IDF: %s", exc)
                self._dense_embeddings = None
                self._embedding_backend = "tfidf"
        else:
            self._dense_embeddings = None
            self._embedding_backend = "tfidf"

        self.chunks.extend(new_chunk_records)
        doc_info = {
            "doc_id": extracted.doc_id,
            "filename": extracted.filename,
            "title": extracted.title,
            "num_pages": extracted.num_pages,
            "num_chunks": len(new_chunk_records),
            "abstract_preview": extracted.abstract_preview,
        }
        self.docs[extracted.doc_id] = doc_info
        self._save()
        return IndexedDocumentInfo(**doc_info)

    def list_documents(self) -> list[IndexedDocumentInfo]:
        """Return metadata for all currently indexed documents."""
        return [IndexedDocumentInfo(**meta) for meta in self.docs.values()]

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and all its chunks from the store."""
        if doc_id not in self.docs:
            return False
        keep_indices = [
            idx for idx, chunk in enumerate(self.chunks)
            if chunk["metadata"].get("doc_id") != doc_id
        ]
        self.chunks = [self.chunks[idx] for idx in keep_indices]
        if self._dense_embeddings is not None:
            if keep_indices:
                self._dense_embeddings = self._dense_embeddings[keep_indices]
            else:
                self._dense_embeddings = None
        del self.docs[doc_id]
        self._save()
        return True

    def clear(self) -> None:
        """Delete all documents and chunks from the vector store."""
        self.docs = {}
        self.chunks = []
        self._dense_embeddings = None
        self._embedding_backend = "tfidf"
        self._save()

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k relevant Document chunks along with similarity scores in [0, 1]."""
        if not self.chunks or not query.strip():
            return []

        candidate_indices = [
            idx for idx, chunk in enumerate(self.chunks)
            if not doc_ids or chunk["metadata"].get("doc_id") in doc_ids
        ]
        if not candidate_indices:
            return []

        texts = [self.chunks[idx]["content"] for idx in candidate_indices]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform(texts + [query])
        lexical_scores = cosine_similarity(matrix[-1], matrix[:-1])[0]

        dense_scores: np.ndarray | None = None
        if self._dense_embeddings is not None and self._embedding_backend != "tfidf":
            embedder, backend_name = self._get_dense_embedder()
            if embedder is not None and backend_name == self._embedding_backend:
                try:
                    q_vec = np.asarray(embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
                    cand_matrix = self._dense_embeddings[candidate_indices]
                    dense_scores = cosine_similarity(q_vec, cand_matrix)[0]
                except Exception as exc:
                    logger.warning("Dense query embedding failed, falling back to TF-IDF: %s", exc)

        if dense_scores is not None:
            scores = 0.75 * np.clip(dense_scores, 0.0, 1.0) + 0.25 * np.clip(lexical_scores, 0.0, 1.0)
        else:
            scores = lexical_scores

        top_order = np.argsort(scores)[::-1][:k]
        results: list[tuple[Document, float]] = []
        for pos in top_order:
            chunk = self.chunks[candidate_indices[pos]]
            score = float(np.clip(scores[pos], 0.0, 1.0))
            results.append(
                (
                    Document(page_content=chunk["content"], metadata=dict(chunk["metadata"])),
                    round(score, 4),
                )
            )
        return results

    def stats(self) -> dict[str, Any]:
        """Return summary statistics of the vector database."""
        return {
            "total_documents": len(self.docs),
            "total_chunks": len(self.chunks),
            "embedding_backend": self._embedding_backend,
            "store_dir": str(self.store_dir),
        }


def get_vector_store(settings: Settings | None = None) -> HybridPersistentVectorStore:
    """Factory returning the configured persistent vector store."""
    cfg = settings or get_settings()
    return HybridPersistentVectorStore(cfg.vector_path, settings=cfg)

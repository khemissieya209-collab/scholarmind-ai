"""RAG subsystem: PDF ingestion, persistent vector indexing, and citation-backed Q&A."""

from scholarmind.rag.pdf_loader import ExtractedDocument, load_and_chunk_pdf
from scholarmind.rag.rag_chain import RAGAnswer, SourceCitation, answer_question
from scholarmind.rag.vector_store import HybridPersistentVectorStore, get_vector_store

__all__ = [
    "ExtractedDocument",
    "HybridPersistentVectorStore",
    "RAGAnswer",
    "SourceCitation",
    "answer_question",
    "get_vector_store",
    "load_and_chunk_pdf",
]

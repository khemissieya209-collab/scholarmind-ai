"""Citation-backed LangChain RAG Question-Answering Chain."""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from scholarmind.config import Settings
from scholarmind.llm.provider import ProviderStatus, get_chat_model
from scholarmind.rag.vector_store import HybridPersistentVectorStore, get_vector_store


@dataclass
class SourceCitation:
    """Single retrieved passage backing a RAG response."""

    source: str
    title: str
    page: int
    score: float
    excerpt: str


@dataclass
class RAGAnswer:
    """Structured answer returned by the RAG assistant."""

    question: str
    answer: str
    citations: list[SourceCitation] = field(default_factory=list)
    provider: ProviderStatus | None = None


RAG_SYSTEM_PROMPT = """Tu es ScholarMind RAG, un assistant de recherche scientifique rigoureux.
Réponds à la question de l'utilisateur UNIQUEMENT à partir des extraits documentaires fournis.
Règles strictes :
1. Cite toujours tes sources sous la forme [Source: nom_fichier, p.X].
2. Réponds dans la même langue que la question (français ou anglais).
3. Ne confonds jamais le score de similarité d'un extrait avec un score de benchmark, et ne réinvente jamais un acronyme (ex: RAG signifie Retrieval-Augmented Generation).
4. Si les extraits ne contiennent pas l'information demandée, indique-le clairement sans extrapoler.
5. Structure ta réponse de façon claire (points clés, méthodes, résultats si présents dans les extraits)."""


def answer_question(
    question: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
    preferred_provider: str | None = None,
    vector_store: HybridPersistentVectorStore | None = None,
    settings: Settings | None = None,
) -> RAGAnswer:
    """Retrieve relevant PDF chunks and generate a grounded answer with citations."""
    store = vector_store or get_vector_store(settings)
    retrieved = store.similarity_search_with_score(question, k=top_k, doc_ids=doc_ids)

    if not retrieved:
        return RAGAnswer(
            question=question,
            answer=(
                "Aucun document pertinent n'a été trouvé dans la base vectorielle. "
                "Veuillez d'abord importer des articles PDF ou charger le corpus d'exemple."
            ),
            citations=[],
            provider=None,
        )

    citations: list[SourceCitation] = []
    context_blocks: list[str] = []
    for idx, (doc, score) in enumerate(retrieved, start=1):
        source = str(doc.metadata.get("source", "document.pdf"))
        title = str(doc.metadata.get("title", source))
        page = int(doc.metadata.get("page", 1))
        excerpt = " ".join(doc.page_content.split())
        citations.append(
            SourceCitation(
                source=source,
                title=title,
                page=page,
                score=score,
                excerpt=excerpt[:420],
            )
        )
        context_blocks.append(
            f"[Source {idx}: {source} | Page {page} | Score {score:.2f}]\n{doc.page_content}"
        )

    llm, status = get_chat_model(preferred_mode=preferred_provider, settings=settings)
    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"Question : {question}\n\n"
        f"Extraits documentaires :\n{context_text}\n\n"
        "Fournis une réponse précise, structurée et appuyée sur les citations."
    )
    response = llm.invoke(
        [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    return RAGAnswer(
        question=question,
        answer=str(response.content),
        citations=citations,
        provider=status,
    )

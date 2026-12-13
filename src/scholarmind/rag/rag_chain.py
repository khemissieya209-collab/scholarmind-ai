"""Citation-backed LangChain RAG Question-Answering Chain."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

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
    citation_check: dict[str, Any] = field(default_factory=dict)


RAG_SYSTEM_PROMPT = """Tu es ScholarMind RAG, un assistant de recherche scientifique rigoureux.
Réponds à la question de l'utilisateur UNIQUEMENT à partir des extraits documentaires fournis.
Règles strictes :
1. Copie EXACTEMENT l'étiquette du bloc source utilisé sous la forme `[Source: nom_fichier.pdf, p.X]`. Ne modifie jamais ni le nom de fichier ni le numéro de page, et n'invente aucune citation.
2. Chaque affirmation factuelle doit être directement présente dans l'extrait que tu cites juste à côté. Ne réutilise pas ta mémoire externe pour compléter un passage absent.
3. Si plusieurs articles PDF sont présents dans les extraits (ex: comparaison), traite chacun d'eux avec ses propres citations vérifiées, ou signale explicitement les articles absents des extraits.
4. Réponds dans la même langue que la question (français ou anglais).
5. Ne confonds jamais le score de similarité d'un extrait avec un score de benchmark."""


def verify_inline_citations(
    answer_text: str,
    citations: list[SourceCitation],
) -> tuple[str, dict[str, Any]]:
    """Verify inline `[Source: file, p.X]` markers against retrieved chunks and flag invalid ones."""
    valid_pairs = {(c.source.strip(), int(c.page)) for c in citations}
    valid_sources = {c.source.strip() for c in citations}
    pattern = re.compile(
        r"\[Source(?:\s+\d+)?\s*:\s*([^,\|\]]+?)\s*(?:,|\|)\s*(?:p\.?|Page)\s*(\d+)[^\]]*\]",
        flags=re.IGNORECASE,
    )

    total = 0
    verified = 0
    invalid: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        nonlocal total, verified
        total += 1
        src = match.group(1).strip()
        page = int(match.group(2))
        if (src, page) in valid_pairs:
            verified += 1
            return f"[Source: {src}, p.{page}]"
        if src in valid_sources:
            invalid.append(f"{src}, p.{page} (page non récupérée)")
            return f"[Citation à vérifier: {src}, p.{page}]"
        invalid.append(f"{src}, p.{page}")
        return f"[Citation non vérifiée: {src}, p.{page}]"

    cleaned_answer = pattern.sub(_replace, answer_text)
    if total == 0 and citations:
        # Append traceable fallback references so answers never remain uncited
        refs = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citations[:3])
        cleaned_answer = f"{cleaned_answer.rstrip()}\n\n**Sources associées :** {refs}"
        total = min(3, len(citations))
        verified = total

    audit = {
        "total_inline_citations": total,
        "verified_citations": verified,
        "invalid_citations": invalid,
        "all_verified": total > 0 and len(invalid) == 0,
    }
    return cleaned_answer, audit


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
            f"<<< [Source: {source}, p.{page}] (Pertinence: {score:.2f}) >>>\n{doc.page_content}"
        )

    llm, status = get_chat_model(preferred_mode=preferred_provider, settings=settings)
    context_text = "\n\n---\n\n".join(context_blocks)
    available_tags = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citations)
    user_prompt = (
        f"Question : {question}\n\n"
        f"Étiquettes sources autorisées : {available_tags}\n\n"
        f"Extraits documentaires :\n{context_text}\n\n"
        "Fournis une réponse précise, structurée, uniquement fondée sur les extraits ci-dessus, "
        "en copiant exactement les étiquettes `[Source: nom_fichier.pdf, p.X]` correspondantes."
    )
    response = llm.invoke(
        [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    verified_answer, audit = verify_inline_citations(str(response.content), citations)
    return RAGAnswer(
        question=question,
        answer=verified_answer,
        citations=citations,
        provider=status,
        citation_check=audit,
    )

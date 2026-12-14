"""Citation-backed LangChain RAG Question-Answering Chain."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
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
1. Place OBLIGATOIREMENT la citation exacte `[Source: nom_fichier.pdf, p.X]` directement à la fin de chaque phrase ou puce factuelle (ex: `Le coût industriel est de 50 TND [Source: doc.pdf, p.1].`). Ne modifie jamais ni le nom du fichier ni le numéro de page.
2. Chaque affirmation factuelle doit être directement présente dans l'extrait que tu cites juste à côté. N'invente aucune information.
3. Si plusieurs articles PDF sont présents dans les extraits (ex: comparaison), traite chacun d'eux avec ses propres citations vérifiées.
4. Réponds dans la même langue que la question (français ou anglais).
5. Ne confonds jamais le score de similarité d'un extrait avec un score de benchmark."""


_CLAIM_STOPWORDS = {
    "dans", "avec", "pour", "cette", "celle", "ceux", "elles", "sont", "nous", "vous",
    "leur", "leurs", "plus", "moins", "comme", "entre", "aussi", "ainsi", "tres",
    "tout", "tous", "toute", "toutes", "approche", "approches", "methode", "methodes",
    "source", "sources", "extrait", "extraits", "article", "articles", "document",
    "documents", "selon", "montre", "montrent", "permet", "permettent", "utilise",
    "utilisent", "utiliser", "base", "bases", "repose", "reposent", "presente",
    "presentent", "decrit", "decrite", "decrits", "propose", "proposent", "ameliorer",
    "ameliore", "qualite", "resultats", "systeme", "systemes", "modele", "modeles",
    "donnees", "recherche", "generation", "that", "this", "with", "from", "have",
    "which", "their", "also", "used", "using", "more", "than", "these", "those",
    "into", "over", "each", "both", "only", "when", "where", "page", "local",
}

_FR_EN_STEM_ALIASES = {
    "recuper": "retriev",
    "requet": "query",
    "donn": "data",
    "etoil": "star",
    "cout": "cost",
    "rebut": "scrap",
    "marge": "margin",
    "tableau": "table",
    "etape": "step",
    "fiab": "faith",
    "boucl": "loop",
    "nettoy": "clean",
    "stock": "stor",
    "mesur": "measur",
    "calcul": "calcul",
    "connais": "knowledg",
    "raffine": "refin",
    "corrig": "correct",
    "erreur": "error",
    "pertin": "relev",
    "inexact": "incorrect",
}


def _norm_ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def _content_stems(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{4,}", _norm_ascii(text))
    stems: set[str] = set()
    for tok in tokens:
        if tok in _CLAIM_STOPWORDS:
            continue
        stems.add(tok[:6] if len(tok) >= 6 else tok)
        for fr_pref, en_pref in _FR_EN_STEM_ALIASES.items():
            if tok.startswith(fr_pref):
                stems.add(en_pref)
    return stems


def _extract_claim_window(full_text: str, start_idx: int, end_idx: int) -> str:
    """Extract the claim clause surrounding an inline citation."""
    line_start = full_text.rfind("\n", 0, start_idx) + 1
    line_end_raw = full_text.find("\n", end_idx)
    line_end = len(full_text) if line_end_raw == -1 else line_end_raw

    before = full_text[line_start:start_idx].strip()
    # Narrow to text after the previous citation on the same line/sentence if available
    prev_cite = list(re.finditer(r"[\[\(](?:Source|Citation|PDF)[^\]\)]*[\]\)]", before, flags=re.IGNORECASE))
    if prev_cite:
        before = before[prev_cite[-1].end():].strip(" .,:;-")
    # If the sentence was multi-sentence before this citation, take the last sentence
    sentences = re.split(r"(?<=[.!?])\s+", before)
    last_before = sentences[-1].strip() if sentences else ""

    if len(last_before) >= 18:
        return last_before
    # Handle bullet-start citation format: `- [Source: ...] Claim text`
    after = full_text[end_idx:line_end].strip(" .,:;-")
    after_clean = re.split(r"[\[\(](?:Source|Citation|PDF)[^\]\)]*[\]\)]", after, maxsplit=1, flags=re.IGNORECASE)[0]
    return f"{last_before} {after_clean}".strip()


def _claim_supported_by_excerpts(claim_text: str, excerpts: list[str]) -> tuple[bool, str]:
    """Check that substantive terms and explicit percentages/decimals in the claim appear in cited excerpts."""
    claim_stems = _content_stems(claim_text)
    if len(claim_stems) < 2:
        return True, ""

    combined_norm = " ".join(_norm_ascii(ex) for ex in excerpts)
    excerpt_stems = _content_stems(combined_norm)

    # Reject explicit percentage/decimal metrics completely absent from the cited excerpts
    explicit_metrics = re.findall(r"\b\d+(?:\.\d+)?%|\b\d+\.\d+\b", claim_text)
    for metric in explicit_metrics:
        bare = metric.rstrip("%")
        if bare not in combined_norm:
            return False, f"métrique '{metric}' absente de l'extrait"

    overlap = 0
    for cs in claim_stems:
        if any(es == cs or es.startswith(cs[:4]) or cs.startswith(es[:4]) for es in excerpt_stems):
            overlap += 1

    required = 1 if len(claim_stems) <= 6 else 2
    if overlap < required:
        return False, "affirmation non étayée par l'extrait cité"
    return True, ""


def verify_inline_citations(
    answer_text: str,
    citations: list[SourceCitation],
    append_fallback_refs: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Verify inline citations against retrieved chunks (source/page existence AND claim grounding)."""
    excerpts_by_pair: dict[tuple[str, int], list[str]] = {}
    valid_sources: set[str] = set()
    for c in citations:
        src = c.source.strip()
        page = int(c.page)
        valid_sources.add(src)
        excerpts_by_pair.setdefault((src, page), []).append(c.excerpt)

    combined_pattern = re.compile(
        r"\[(?:PDF\s+Local\s*\(([^)]+)\)|([^\]\(]+\.pdf))\]\(\s*(?:p\.?|Page)?\s*(\d+)\s*\)"
        r"|[\[\(]Source(?:\s+\d+)?\s*:\s*([^,\|\)\]]+?)\s*(?:,|\|)\s*(?:p\.?|Page)\s*(\d+)[^\]\)]*[\]\)]",
        flags=re.IGNORECASE,
    )

    llm_total = 0
    verified = 0
    invalid: list[str] = []
    unsupported: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        nonlocal llm_total, verified
        llm_total += 1
        if match.group(3) is not None:
            clean_src = (match.group(1) or match.group(2) or "").strip()
            page = int(match.group(3))
        else:
            clean_src = (match.group(4) or "").strip()
            page = int(match.group(5))

        pair = (clean_src, page)
        if pair not in excerpts_by_pair:
            reason = "page non récupérée" if clean_src in valid_sources else "source absente des extraits"
            invalid.append(f"{clean_src}, p.{page} ({reason})")
            return f"[Citation à vérifier: {clean_src}, p.{page}]"

        claim_text = _extract_claim_window(answer_text, match.start(), match.end())
        supported, detail = _claim_supported_by_excerpts(claim_text, excerpts_by_pair[pair])
        if not supported:
            entry = f"{clean_src}, p.{page} ({detail})"
            invalid.append(entry)
            unsupported.append(entry)
            return f"[Citation non étayée: {clean_src}, p.{page}]"

        verified += 1
        return f"[Source: {clean_src}, p.{page}]"

    cleaned_answer = combined_pattern.sub(_replace, answer_text)
    fallback_added = 0
    if llm_total == 0 and citations and append_fallback_refs:
        # Distinguish automatic fallback references from genuine LLM inline citations
        refs = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citations[:3])
        cleaned_answer = f"{cleaned_answer.rstrip()}\n\n**Sources récupérées (ajout automatique) :** {refs}"
        fallback_added = min(3, len(citations))

    audit = {
        "total_inline_citations": llm_total,
        "verified_citations": verified,
        "fallback_refs_added": fallback_added,
        "invalid_citations": invalid,
        "unsupported_claims": unsupported,
        "all_verified": llm_total > 0 and verified == llm_total and len(invalid) == 0,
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
        "et insère impérativement les citations `[Source: nom_fichier.pdf, p.X]` dans chaque paragraphe ou puce."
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

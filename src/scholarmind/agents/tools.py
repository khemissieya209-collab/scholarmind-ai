"""External research tools (arXiv API, Wikipedia, and structured comparison helpers)."""

from __future__ import annotations

import logging
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Any

import requests

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "en",
    "et", "est", "il", "la", "le", "les", "leur", "ou", "par", "pas", "pour",
    "que", "qui", "se", "sur", "un", "une", "vos", "votre",
    "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "is", "of", "on", "or", "that", "the", "to", "using", "what", "with",
}

OFFLINE_ARXIV_FALLBACK: list[dict[str, Any]] = [
    {
        "id": "arXiv:2005.11401",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": ["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus"],
        "published": "2020",
        "summary": (
            "Introduces RAG combining pre-trained parametric seq2seq memory with a non-parametric "
            "dense Wikipedia index via MIPS retrieval, improving factual accuracy and provenance."
        ),
        "url": "https://arxiv.org/abs/2005.11401",
        "source_mode": "offline_curated",
    },
    {
        "id": "arXiv:2312.10997",
        "title": "Retrieval-Augmented Generation for Large Language Models: A Survey",
        "authors": ["Yunfan Gao", "Yun Xiong", "Xinyu Gao"],
        "published": "2024",
        "summary": (
            "Categorizes Naive, Advanced, and Modular RAG paradigms, analyzing pre-retrieval, "
            "hybrid retrieval, reranking, and evaluation metrics such as faithfulness and context recall."
        ),
        "url": "https://arxiv.org/abs/2312.10997",
        "source_mode": "offline_curated",
    },
    {
        "id": "arXiv:2308.08155",
        "title": "AutoGen & Stateful Multi-Agent LLM Frameworks for Complex Reasoning",
        "authors": ["Qingyun Wu", "Gagan Bansal", "Jieyu Zhang"],
        "published": "2023",
        "summary": (
            "Demonstrates that decomposing reasoning into specialized collaborative agents with tool "
            "execution and critic feedback outperforms single-prompt LLM pipelines."
        ),
        "url": "https://arxiv.org/abs/2308.08155",
        "source_mode": "offline_curated",
    },
    {
        "id": "arXiv:2401.15884",
        "title": "Corrective Retrieval Augmented Generation (CRAG)",
        "authors": ["Shi-Qi Yan", "Jia-Chen Gu", "Yun Zhu"],
        "published": "2024",
        "summary": (
            "Adds a lightweight retrieval evaluator to score retrieved passages and trigger corrective "
            "web searches whenever local document relevance falls below a confidence threshold."
        ),
        "url": "https://arxiv.org/abs/2401.15884",
        "source_mode": "offline_curated",
    },
]


@dataclass
class ArxivPaper:
    """Normalized metadata for a scientific paper from arXiv."""

    id: str
    title: str
    authors: list[str]
    published: str
    summary: str
    url: str
    source_mode: str = "live_arxiv"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_keywords(clean_query: str) -> list[str]:
    ascii_text = unicodedata.normalize("NFKD", clean_query).encode("ascii", "ignore").decode("ascii")
    raw_tokens = [t.strip(",.;:!?()[]{}\"'") for t in ascii_text.split()]
    return [t for t in raw_tokens if len(t) >= 3 and t.lower() not in _STOPWORDS]


def _query_arxiv_api(search_expr: str, max_results: int, timeout: float) -> list[dict[str, Any]]:
    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": search_expr,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = requests.get(
        url,
        params=params,
        timeout=timeout,
        headers={"User-Agent": "ScholarMindAI/1.0 (Academic Research Platform)"},
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        short_id = raw_id.rsplit("/", 1)[-1] if raw_id else "arXiv"
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:4]
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ][:4]
        if title:
            papers.append(
                ArxivPaper(
                    id=f"arXiv:{short_id}",
                    title=title,
                    authors=[a for a in authors if a],
                    published=published or "2025",
                    summary=summary[:420],
                    url=raw_id or f"https://arxiv.org/abs/{short_id}",
                    source_mode="live_arxiv",
                ).to_dict()
            )
    return papers


def search_arxiv(query: str, max_results: int = 4, timeout: float = 6.0) -> list[dict[str, Any]]:
    """Query arXiv Atom API and return normalized papers, falling back cleanly if offline."""
    clean_query = " ".join(query.strip().split())
    if not clean_query:
        return []

    keywords = _extract_keywords(clean_query)
    candidate_exprs: list[str] = []
    if len(keywords) >= 2:
        candidate_exprs.append(" AND ".join(f"all:{t}" for t in keywords[:3]))
        if len(keywords) > 3:
            candidate_exprs.append(" AND ".join(f"all:{t}" for t in keywords[-2:]))
        candidate_exprs.append(" OR ".join(f"all:{t}" for t in keywords[:5]))
    elif keywords:
        candidate_exprs.append(f"all:{keywords[0]}")
    else:
        candidate_exprs.append(f"all:{clean_query}")

    try:
        for expr in candidate_exprs:
            papers = _query_arxiv_api(expr, max_results=max_results, timeout=timeout)
            if papers:
                return papers
    except Exception as exc:
        logger.info("arXiv live query unavailable (%s); using curated fallback corpus.", exc)

    # Filter curated fallback by simple keyword overlap, or return top entries
    tokens = {t.lower() for t in clean_query.split() if len(t) > 2}
    scored: list[tuple[int, dict[str, Any]]] = []
    for paper in OFFLINE_ARXIV_FALLBACK:
        haystack = f"{paper['title']} {paper['summary']}".lower()
        overlap = sum(1 for tok in tokens if tok in haystack)
        scored.append((overlap, dict(paper)))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:max_results]]


def search_wikipedia(query: str, timeout: float = 4.0) -> dict[str, str]:
    """Retrieve a concise conceptual overview from Wikipedia REST API."""
    clean = query.strip().replace(" ", "_")
    if not clean:
        return {}
    try:
        resp = requests.get(
            f"https://fr.wikipedia.org/api/rest_v1/page/summary/{clean}",
            timeout=timeout,
            headers={"User-Agent": "ScholarMindAI/1.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            return {
                "title": data.get("title", query),
                "extract": data.get("extract", "")[:400],
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            }
    except Exception:
        pass
    return {}

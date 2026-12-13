"""Automated Tech Watch (Veille Technologique) service compatible with n8n webhooks."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import requests
from langchain_core.messages import HumanMessage, SystemMessage

from scholarmind.agents.tools import search_arxiv
from scholarmind.config import Settings, get_settings
from scholarmind.llm.provider import get_chat_model

logger = logging.getLogger(__name__)


@dataclass
class WatchItem:
    """Single technology/research news item collected during tech watch."""

    title: str
    source: str
    published: str
    url: str
    summary: str


@dataclass
class TechWatchDigest:
    """Structured daily tech-watch report persisted for dashboard and n8n delivery."""

    digest_id: str
    created_at: str
    topics: list[str]
    trigger_source: str
    provider_model: str
    items: list[dict[str, Any]] = field(default_factory=list)
    executive_summary_md: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetch_hackernews_ai(topic: str, limit: int = 2, timeout: float = 4.0) -> list[WatchItem]:
    """Fetch recent AI engineering stories via HackerNews Algolia API."""
    try:
        resp = requests.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": topic, "tags": "story", "hitsPerPage": limit},
            timeout=timeout,
        )
        if resp.status_code == 200:
            hits = resp.json().get("hits", [])
            items: list[WatchItem] = []
            for h in hits:
                title = (h.get("title") or "").strip()
                url = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID', '')}"
                created = (h.get("created_at") or "")[:10]
                if title:
                    items.append(
                        WatchItem(
                            title=title,
                            source="HackerNews",
                            published=created or datetime.now().strftime("%Y-%m-%d"),
                            url=url,
                            summary=f"Discussion technique ({h.get('points', 0)} points, {h.get('num_comments', 0)} commentaires).",
                        )
                    )
            return items
    except Exception as exc:
        logger.info("HackerNews API unavailable (%s); continuing with arXiv.", exc)
    return []


def run_tech_watch(
    topics: list[str] | None = None,
    trigger_source: str = "manual_dashboard",
    preferred_provider: str = "auto",
    external_items: list[dict[str, Any]] | None = None,
    settings: Settings | None = None,
) -> TechWatchDigest:
    """Collect latest papers/news on topics, synthesize a digest, and persist to disk."""
    cfg = settings or get_settings()
    active_topics = [t.strip() for t in (topics or ["RAG", "LangGraph", "Multi-Agent Systems"]) if t.strip()]

    collected: list[WatchItem] = []
    if external_items:
        for item in external_items:
            collected.append(
                WatchItem(
                    title=str(item.get("title", "Actualité IA")),
                    source=str(item.get("source", "n8n-feed")),
                    published=str(item.get("published", datetime.now().strftime("%Y-%m-%d"))),
                    url=str(item.get("url", "")),
                    summary=str(item.get("summary", ""))[:360],
                )
            )

    seen_titles: set[str] = {i.title.lower() for i in collected}
    if len(collected) < 3:
        for topic in active_topics[:4]:
            for paper in search_arxiv(topic, max_results=2):
                if paper["title"].lower() not in seen_titles:
                    seen_titles.add(paper["title"].lower())
                    collected.append(
                        WatchItem(
                            title=paper["title"],
                            source=f"arXiv ({paper['source_mode']})",
                            published=paper["published"],
                            url=paper["url"],
                            summary=paper["summary"],
                        )
                    )
            for hn_item in _fetch_hackernews_ai(topic, limit=1):
                if hn_item.title.lower() not in seen_titles:
                    seen_titles.add(hn_item.title.lower())
                    collected.append(hn_item)

    llm, status = get_chat_model(preferred_mode=preferred_provider, settings=cfg)
    bullet_input = "\n".join(
        f"- [{item.source}] {item.title} ({item.published}): {item.summary[:220]}"
        for item in collected[:8]
    )
    resp = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Tu es l'agent de Veille Technologique IA (module n8n). "
                    "Rédige un bulletin de veille quotidien clair en français avec les tendances émergentes "
                    "et 3 actions recommandées pour un chercheur/ingénieur IA."
                )
            ),
            HumanMessage(
                content=(
                    f"Thématiques surveillées : {', '.join(active_topics)}\n\n"
                    f"Nouveautés collectées :\n{bullet_input}"
                )
            ),
        ]
    )

    now = datetime.now()
    digest_id = f"digest_{now.strftime('%Y%m%d_%H%M%S')}"
    digest = TechWatchDigest(
        digest_id=digest_id,
        created_at=now.isoformat(timespec="seconds"),
        topics=active_topics,
        trigger_source=trigger_source,
        provider_model=status.model_name,
        items=[asdict(i) for i in collected[:10]],
        executive_summary_md=str(resp.content),
    )

    out_file = cfg.veille_path / f"{digest_id}.json"
    out_file.write_text(json.dumps(digest.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return digest


def list_digests(settings: Settings | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Load recent persisted tech-watch digests sorted newest first."""
    cfg = settings or get_settings()
    files = sorted(cfg.veille_path.glob("digest_*.json"), reverse=True)[:limit]
    results: list[dict[str, Any]] = []
    for f in files:
        try:
            results.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return results

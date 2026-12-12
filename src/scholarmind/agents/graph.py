"""LangGraph Multi-Agent Research Pipeline: Supervisor -> Bibliographer -> RAG Analyst -> Comparator/Critic -> Report Writer."""

from __future__ import annotations

import operator
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scholarmind.agents.report_pdf import export_markdown_to_pdf
from scholarmind.agents.tools import search_arxiv, search_wikipedia
from scholarmind.config import Settings, get_settings
from scholarmind.llm.provider import get_chat_model
from scholarmind.rag.vector_store import HybridPersistentVectorStore, get_vector_store


class AgentStepLog(TypedDict):
    agent: str
    status: str
    summary: str
    timestamp: str


class ResearchState(TypedDict):
    """Shared state circulating across the LangGraph multi-agent nodes."""

    topic: str
    mode: Literal["hybrid", "pdf_only", "web_only"]
    preferred_provider: str
    sub_queries: list[str]
    web_papers: list[dict[str, Any]]
    wiki_context: dict[str, str]
    rag_findings: list[dict[str, Any]]
    comparative_rows: list[dict[str, str]]
    critic_feedback: str
    needs_refinement: bool
    iteration: int
    max_iterations: int
    final_report_md: str
    report_pdf_path: str
    provider_info: dict[str, Any]
    trace: Annotated[list[AgentStepLog], operator.add]


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _extract_sub_queries(topic: str) -> list[str]:
    cleaned = " ".join(topic.strip().split())
    queries = [cleaned]
    if " et " in cleaned.lower() or " and " in cleaned.lower():
        parts = re.split(r"\s+(?:et|and|,)\s+", cleaned, flags=re.IGNORECASE)
        for part in parts:
            if len(part.strip()) >= 4:
                queries.append(part.strip())
    return queries[:3]


def build_research_graph(
    vector_store: HybridPersistentVectorStore | None = None,
    settings: Settings | None = None,
):
    """Compile and return the LangGraph multi-agent StateGraph with MemorySaver checkpointing."""
    cfg = settings or get_settings()
    store = vector_store or get_vector_store(cfg)

    def supervisor_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        mode = state.get("mode", "hybrid")
        sub_queries = _extract_sub_queries(topic)
        _, status = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)
        return {
            "sub_queries": sub_queries,
            "iteration": state.get("iteration", 0) + 1,
            "provider_info": {
                "mode": status.mode,
                "model_name": status.model_name,
                "reason": status.reason,
            },
            "trace": [
                {
                    "agent": "Agent 0 — Coordinateur (Supervisor)",
                    "status": "completed",
                    "summary": (
                        f"Planification en mode '{mode}' avec {len(sub_queries)} sous-requête(s) "
                        f"| Moteur : {status.model_name}."
                    ),
                    "timestamp": _now(),
                }
            ],
        }

    def route_after_supervisor(state: ResearchState) -> str:
        if state.get("mode") == "pdf_only":
            return "rag_analyst"
        return "bibliographer"

    def bibliographer_node(state: ResearchState) -> dict[str, Any]:
        queries = state.get("sub_queries") or [state["topic"]]
        collected: list[dict[str, Any]] = list(state.get("web_papers", []))
        seen_ids = {p.get("id") for p in collected}

        for q in queries[:2]:
            for paper in search_arxiv(q, max_results=3):
                if paper["id"] not in seen_ids:
                    seen_ids.add(paper["id"])
                    collected.append(paper)

        wiki = state.get("wiki_context") or search_wikipedia(queries[0])
        live_count = sum(1 for p in collected if p.get("source_mode") == "live_arxiv")
        source_label = "arXiv Live API" if live_count > 0 else "Corpus arXiv local de secours"
        return {
            "web_papers": collected[:6],
            "wiki_context": wiki,
            "trace": [
                {
                    "agent": "Agent 1 — Recherche Bibliographique & Web",
                    "status": "completed",
                    "summary": f"{len(collected[:6])} article(s) collecté(s) via {source_label}.",
                    "timestamp": _now(),
                }
            ],
        }

    def route_after_bibliographer(state: ResearchState) -> str:
        if state.get("mode") == "web_only":
            return "comparator_critic"
        return "rag_analyst"

    def rag_analyst_node(state: ResearchState) -> dict[str, Any]:
        queries = state.get("sub_queries") or [state["topic"]]
        findings: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int, str]] = set()

        for q in queries:
            for doc, score in store.similarity_search_with_score(q, k=4):
                source = str(doc.metadata.get("source", "document.pdf"))
                page = int(doc.metadata.get("page", 1))
                snippet = " ".join(doc.page_content.split())
                key = (source, page, snippet[:80])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                findings.append(
                    {
                        "source": source,
                        "title": str(doc.metadata.get("title", source)),
                        "page": page,
                        "score": score,
                        "excerpt": snippet[:380],
                    }
                )

        findings.sort(key=lambda item: item["score"], reverse=True)
        top_findings = findings[:6]
        return {
            "rag_findings": top_findings,
            "trace": [
                {
                    "agent": "Agent 2 — Analyste PDF / RAG",
                    "status": "completed",
                    "summary": (
                        f"{len(top_findings)} passage(s) extrait(s) de la base vectorielle "
                        f"({store.stats()['total_documents']} PDF indexé(s))."
                    ),
                    "timestamp": _now(),
                }
            ],
        }

    def comparator_critic_node(state: ResearchState) -> dict[str, Any]:
        web_papers = state.get("web_papers", [])
        rag_findings = state.get("rag_findings", [])
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", 2)

        rows: list[dict[str, str]] = []
        for p in web_papers[:4]:
            rows.append(
                {
                    "Source": f"{p['title'][:65]} ({p['published']})",
                    "Origine": p.get("id", "arXiv"),
                    "Approche / Focus": p.get("summary", "")[:140] + "...",
                    "Apport Principal": "État de l'art externe & benchmark",
                }
            )
        seen_pdfs: set[str] = set()
        for f in rag_findings:
            src = f["source"]
            if src in seen_pdfs:
                continue
            seen_pdfs.add(src)
            rows.append(
                {
                    "Source": f"{f['title'][:65]} (p.{f['page']})",
                    "Origine": f"PDF Local ({src})",
                    "Approche / Focus": f["excerpt"][:140] + "...",
                    "Apport Principal": f"Pertinence RAG {f['score']:.2f}",
                }
            )

        llm, _ = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)
        prompt = (
            f"Sujet de recherche : {state['topic']}\n"
            f"Nombre de papiers web : {len(web_papers)} | Passages RAG PDF : {len(rag_findings)}\n"
            "Éléments collectés :\n"
            + "\n".join(f"- [{r['Origine']}] {r['Source']}: {r['Approche / Focus']}" for r in rows)
        )
        critic_msg = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Tu es l'Agent 3 (Comparateur de Méthodes & Critique). "
                        "Compare les approches collectées, identifie les forces, limites et vérifie la cohérence."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )

        # Conditional refinement if hybrid mode lacks web or RAG evidence on first pass
        insufficient = (
            state.get("mode") == "hybrid"
            and iteration < max_iter
            and (len(web_papers) == 0 or (store.stats()["total_documents"] > 0 and len(rag_findings) == 0))
        )

        return {
            "comparative_rows": rows,
            "critic_feedback": str(critic_msg.content),
            "needs_refinement": insufficient,
            "trace": [
                {
                    "agent": "Agent 3 — Comparateur & Vérificateur Critique",
                    "status": "refining" if insufficient else "completed",
                    "summary": (
                        f"Matrice comparative générée ({len(rows)} sources croisées). "
                        + ("Relance de collecte demandée." if insufficient else "Couverture validée.")
                    ),
                    "timestamp": _now(),
                }
            ],
        }

    def route_after_critic(state: ResearchState) -> str:
        if state.get("needs_refinement"):
            return "supervisor"
        return "report_writer"

    def report_writer_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        rows = state.get("comparative_rows", [])
        web_papers = state.get("web_papers", [])
        rag_findings = state.get("rag_findings", [])
        critic_feedback = state.get("critic_feedback", "")

        llm, status = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)
        synthesis_prompt = (
            f"Sujet : {topic}\n\n"
            f"Analyse critique de l'Agent 3 :\n{critic_feedback}\n\n"
            "Extraits PDF RAG :\n"
            + "\n".join(f"- {f['source']} (p.{f['page']}): {f['excerpt'][:200]}" for f in rag_findings[:4])
            + "\n\nArticles arXiv :\n"
            + "\n".join(f"- {p['id']} ({p['published']}) {p['title']}: {p['summary'][:180]}" for p in web_papers[:4])
        )
        writer_resp = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Tu es l'Agent 4 (Rédacteur du Rapport Scientifique Final). "
                        "Rédige une synthèse académique claire en français avec résumé, résultats et recommandations."
                    )
                ),
                HumanMessage(content=synthesis_prompt),
            ]
        )

        # Build rich structured Markdown report combining LLM narrative + comparative table + citations
        table_lines = [
            "| Source | Origine | Focus / Méthode | Apport |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for r in rows:
            src = r["Source"].replace("|", "/")
            orig = r["Origine"].replace("|", "/")
            focus = r["Approche / Focus"].replace("|", "/")
            gain = r["Apport Principal"].replace("|", "/")
            table_lines.append(f"| {src} | {orig} | {focus} | {gain} |")

        refs_lines = [
            f"- **{p['id']}** — *{p['title']}* ({p['published']}). [{p['url']}]({p['url']})"
            for p in web_papers
        ]
        for f in rag_findings[:4]:
            refs_lines.append(
                f"- **PDF Local** — *{f['title']}* (`{f['source']}`, p.{f['page']}, score `{f['score']:.2f}`)"
            )

        report_md = (
            f"# Rapport de Recherche Multi-Agents : {topic}\n\n"
            f"> Généré automatiquement par **ScholarMind AI** (LangGraph + RAG + arXiv) — Moteur : `{status.model_name}`\n\n"
            f"{writer_resp.content}\n\n"
            "## Tableau Comparatif des Travaux Analysés\n\n"
            + "\n".join(table_lines)
            + "\n\n## Analyse Critique & Validation\n\n"
            + f"{critic_feedback}\n\n"
            + "## Références & Sources Traçables\n\n"
            + ("\n".join(refs_lines) if refs_lines else "- Aucune référence externe.")
        )

        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.lower()).strip("_")[:40] or "rapport"
        pdf_path = cfg.reports_path / f"rapport_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        export_markdown_to_pdf(f"Rapport Scientifique : {topic}", report_md, pdf_path)

        return {
            "final_report_md": report_md,
            "report_pdf_path": str(pdf_path),
            "trace": [
                {
                    "agent": "Agent 4 — Rédacteur du Rapport Final",
                    "status": "completed",
                    "summary": f"Rapport Markdown et export PDF générés ({Path(pdf_path).name}).",
                    "timestamp": _now(),
                }
            ],
        }

    workflow = StateGraph(ResearchState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("bibliographer", bibliographer_node)
    workflow.add_node("rag_analyst", rag_analyst_node)
    workflow.add_node("comparator_critic", comparator_critic_node)
    workflow.add_node("report_writer", report_writer_node)

    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"bibliographer": "bibliographer", "rag_analyst": "rag_analyst"},
    )
    workflow.add_conditional_edges(
        "bibliographer",
        route_after_bibliographer,
        {"rag_analyst": "rag_analyst", "comparator_critic": "comparator_critic"},
    )
    workflow.add_edge("rag_analyst", "comparator_critic")
    workflow.add_conditional_edges(
        "comparator_critic",
        route_after_critic,
        {"supervisor": "supervisor", "report_writer": "report_writer"},
    )
    workflow.add_edge("report_writer", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


def get_graph_mermaid(settings: Settings | None = None) -> str:
    """Return the live LangGraph Mermaid diagram generated from the compiled StateGraph."""
    compiled = build_research_graph(settings=settings)
    return compiled.get_graph().draw_mermaid()


def run_research_pipeline(
    topic: str,
    mode: Literal["hybrid", "pdf_only", "web_only"] = "hybrid",
    preferred_provider: str = "auto",
    thread_id: str = "default-research-thread",
    vector_store: HybridPersistentVectorStore | None = None,
    settings: Settings | None = None,
) -> ResearchState:
    """Execute the full multi-agent LangGraph pipeline and return the final state."""
    compiled = build_research_graph(vector_store=vector_store, settings=settings)
    initial_state: ResearchState = {
        "topic": topic,
        "mode": mode,
        "preferred_provider": preferred_provider,
        "sub_queries": [],
        "web_papers": [],
        "wiki_context": {},
        "rag_findings": [],
        "comparative_rows": [],
        "critic_feedback": "",
        "needs_refinement": False,
        "iteration": 0,
        "max_iterations": 2,
        "final_report_md": "",
        "report_pdf_path": "",
        "provider_info": {},
        "trace": [],
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = compiled.invoke(initial_state, config=config)
    return result

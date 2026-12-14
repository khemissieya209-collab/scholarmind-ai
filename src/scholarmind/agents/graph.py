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
from scholarmind.rag.rag_chain import SourceCitation, verify_inline_citations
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
    effective_mode: str
    preferred_provider: str
    sub_queries: list[str]
    web_papers: list[dict[str, Any]]
    wiki_context: dict[str, str]
    rag_findings: list[dict[str, Any]]
    comparative_rows: list[dict[str, str]]
    critic_feedback: str
    critic_audit: dict[str, Any]
    needs_refinement: bool
    iteration: int
    max_iterations: int
    final_report_md: str
    report_pdf_path: str
    provider_info: dict[str, Any]
    citation_audit: dict[str, Any]
    trace: Annotated[list[AgentStepLog], operator.add]


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _prefers_local_pdfs_only(topic: str) -> bool:
    """Detect whether the prompt explicitly instructs using only imported/local PDF documents."""
    low = " ".join(topic.lower().split())
    patterns = (
        r"\buniquement\s+(?:sur\s+|a\s+partir\s+d(?:es|u)\s+|à\s+partir\s+d(?:es|u)\s+|avec\s+|dans\s+)?(?:les\s+|nos\s+|mes\s+|ces\s+)?(?:pdf|documents?|articles?|fichiers?|corpus)\b",
        r"\b(?:exclusivement|seulement|strictement)\s+(?:sur\s+|a\s+partir\s+d(?:es|u)\s+|à\s+partir\s+d(?:es|u)\s+|avec\s+|dans\s+)?(?:les\s+|nos\s+|mes\s+|ces\s+)?(?:pdf|documents?|articles?|fichiers?|corpus)\b",
        r"\b(?:sans|pas\s+d[e']|interdir\w*|exclur\w*|aucun[e]?|ne\s+pas\s+\w+)\s+(?:[\w'àâéèêîôùû]+\s+){0,3}(?:sources?\s+externes?|articles?\s+externes?|web|internet|arxiv)\b",
        r"\b(?:pdf|articles?|documents?|fichiers?)\s+(?:pdf\s+)?(?:import[ée]s?|locaux|fournis?|charg[ée]s?|t[ée]l[ée]vers[ée]s?)\b",
        r"\b(?:bas[ée]e?s?\s+sur|a\s+partir\s+d(?:es|u)|à\s+partir\s+d(?:es|u)|en\s+utilisant)\s+(?:uniquement\s+|seulement\s+|exclusivement\s+)?(?:les\s+|nos\s+|mes\s+|ces\s+)?(?:\d+|deux|trois|quatre|cinq)?\s*(?:pdf|articles?\s+pdf|documents?\s+pdf|fichiers?\s+pdf)\b",
        r"\bcorpus\s+(?:pdf\s+)?local\s*(?:uniquement|strict|seul)?\b",
        r"\b(?:only\s+(?:from|using)\s+(?:the\s+)?(?:uploaded|imported|local)\s+(?:pdfs?|documents?|papers?)|no\s+external\s+(?:sources|papers)|local\s+pdfs?\s+only)\b",
    )
    return any(re.search(pat, low, flags=re.IGNORECASE) for pat in patterns)


def _extract_sub_queries(topic: str) -> list[str]:
    cleaned = " ".join(topic.strip().split())
    # Strip trailing formatting/instruction clauses that dilute semantic retrieval
    core = re.split(
        r"\.\s*(?:présente|presente|cite|compare|donne|fais|explique|utilise|en utilisant)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    core = re.sub(
        r"\ben utilisant\s+(?:les\s+)?(?:trois|3|\d+)?\s*(?:articles|documents)?\s*pdf\s*(?:import[ée]s?)?",
        "",
        core,
        flags=re.IGNORECASE,
    )
    core = re.sub(
        r"^(?:compare|comparer|analyse|analyser|étudie|etudie|explique|expliquer)\s+(?:les\s+)?(?:approches|méthodes|methodes)?\s*",
        "",
        core,
        flags=re.IGNORECASE,
    ).strip(" .,:;")

    queries: list[str] = [core or cleaned]
    if any(sep in core.lower() for sep in (" et ", " and ", ",")):
        parts = re.split(r"\s*(?:,|\bet\b|\band\b)\s*", core, flags=re.IGNORECASE)
        for part in parts:
            p = part.strip(" .,:;")
            if len(p) >= 4 and p not in queries:
                queries.append(p)
    return queries[:4]


def build_research_graph(
    vector_store: HybridPersistentVectorStore | None = None,
    settings: Settings | None = None,
):
    """Compile and return the LangGraph multi-agent StateGraph with MemorySaver checkpointing."""
    cfg = settings or get_settings()
    store = vector_store or get_vector_store(cfg)

    def supervisor_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        requested_mode = state.get("mode", "hybrid")
        docs_count = store.stats()["total_documents"]
        effective_mode = requested_mode
        scope_note = ""
        if requested_mode != "web_only" and docs_count > 0 and _prefers_local_pdfs_only(topic):
            effective_mode = "pdf_only"
            scope_note = " (corpus PDF local strict imposé par la consigne, sources arXiv désactivées)"
        sub_queries = _extract_sub_queries(topic)
        _, status = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)
        return {
            "effective_mode": effective_mode,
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
                        f"Planification en mode '{effective_mode}'{scope_note} avec {len(sub_queries)} sous-requête(s) "
                        f"| Moteur : {status.model_name}."
                    ),
                    "timestamp": _now(),
                }
            ],
        }

    def bibliographer_node(state: ResearchState) -> dict[str, Any]:
        effective_mode = state.get("effective_mode") or state.get("mode", "hybrid")
        if effective_mode == "pdf_only":
            indexed_docs = store.list_documents()
            return {
                "web_papers": [],
                "wiki_context": {},
                "trace": [
                    {
                        "agent": "Agent 1 — Bibliographe (Périmètre Corpus)",
                        "status": "completed",
                        "summary": (
                            f"Périmètre PDF local strict : {len(indexed_docs)} document(s) catalogué(s), "
                            "aucun article externe arXiv/Web ajouté."
                        ),
                        "timestamp": _now(),
                    }
                ],
            }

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
        effective_mode = state.get("effective_mode") or state.get("mode", "hybrid")
        if effective_mode == "web_only":
            return "comparator_critic"
        return "rag_analyst"

    def rag_analyst_node(state: ResearchState) -> dict[str, Any]:
        queries = state.get("sub_queries") or [state["topic"]]
        findings: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int, str]] = set()

        def _add_hit(doc: Any, score: float) -> None:
            source = str(doc.metadata.get("source", "document.pdf"))
            page = int(doc.metadata.get("page", 1))
            snippet = " ".join(doc.page_content.split())
            key = (source, page, snippet[:80])
            if key in seen_keys:
                return
            seen_keys.add(key)
            findings.append(
                {
                    "source": source,
                    "title": str(doc.metadata.get("title", source)),
                    "page": page,
                    "score": score,
                    "excerpt": snippet[:780],
                }
            )

        # 1. Cross-corpus retrieval per sub-query (focusing on conceptual architecture & mechanisms)
        for q in queries:
            enriched_q = f"{q} architecture method mechanism steps" if len(q.split()) <= 5 else q
            for doc, score in store.similarity_search_with_score(enriched_q, k=4):
                _add_hit(doc, score)

        # 2. Per-document guaranteed pass so every imported PDF contributes distinct pages
        indexed_docs = store.list_documents()
        main_query = queries[0]
        for doc_meta in indexed_docs:
            doc_hits = store.similarity_search_with_score(
                f"{main_query} architecture method",
                k=3,
                doc_ids=[doc_meta.doc_id],
            )
            for doc, score in doc_hits:
                _add_hit(doc, score)

        findings.sort(key=lambda item: item["score"], reverse=True)
        # Keep balanced top hits across distinct (source, page) pairs (up to 9 total, max 3 per PDF)
        top_findings: list[dict[str, Any]] = []
        per_doc_counts: dict[str, int] = {}
        seen_pages: set[tuple[str, int]] = set()
        for item in findings:
            src = item["source"]
            page_key = (src, int(item["page"]))
            if page_key in seen_pages:
                continue
            if per_doc_counts.get(src, 0) < 3:
                top_findings.append(item)
                seen_pages.add(page_key)
                per_doc_counts[src] = per_doc_counts.get(src, 0) + 1
            if len(top_findings) >= 9:
                break

        return {
            "rag_findings": top_findings,
            "trace": [
                {
                    "agent": "Agent 2 — Analyste PDF / RAG",
                    "status": "completed",
                    "summary": (
                        f"{len(top_findings)} passage(s) extrait(s) sur {len(per_doc_counts)} PDF "
                        f"({store.stats()['total_documents']} PDF indexé(s))."
                    ),
                    "timestamp": _now(),
                }
            ],
        }

    def _to_citation_objects(findings: list[dict[str, Any]]) -> list[SourceCitation]:
        return [
            SourceCitation(
                source=str(f["source"]),
                title=str(f.get("title", f["source"])),
                page=int(f["page"]),
                score=float(f.get("score", 0.0)),
                excerpt=str(f.get("excerpt", "")),
            )
            for f in findings
        ]

    def _invoke_with_citation_repair(
        llm: Any,
        system_prompt: str,
        user_prompt: str,
        citation_objs: list[SourceCitation],
    ) -> tuple[str, dict[str, Any]]:
        """Invoke LLM and perform one targeted self-correction pass if citations are missing or ungrounded."""
        resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        verified_text, audit = verify_inline_citations(
            str(resp.content),
            citation_objs,
            append_fallback_refs=False,
        )
        if citation_objs and (audit["total_inline_citations"] == 0 or not audit["all_verified"]):
            issues = ", ".join(audit["invalid_citations"]) if audit["invalid_citations"] else "aucune citation inline [Source: nom_fichier.pdf, p.X]"
            tags_preview = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citation_objs[:6])
            repair_prompt = (
                f"{user_prompt}\n\n"
                f"⚠️ CORRECTION REQUISE (anomalie détectée : {issues}) :\n"
                f"Réécris la réponse en plaçant OBLIGATOIREMENT après chaque affirmation factuelle la citation exacte "
                f"parmi : {tags_preview} (ex: `La clé primaire identifie chaque ligne [Source: doc.pdf, p.1].`). "
                "Assure-toi que chaque affirmation correspond exactement au contenu de la page citée."
            )
            retry_resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=repair_prompt)])
            verified_text, audit = verify_inline_citations(
                str(retry_resp.content),
                citation_objs,
                append_fallback_refs=len(citation_objs) > 0,
            )
        return verified_text, audit

    def comparator_critic_node(state: ResearchState) -> dict[str, Any]:
        effective_mode = state.get("effective_mode") or state.get("mode", "hybrid")
        web_papers = [] if effective_mode == "pdf_only" else state.get("web_papers", [])
        rag_findings = state.get("rag_findings", [])
        iteration = state.get("iteration", 1)
        max_iter = state.get("max_iterations", 2)

        rows: list[dict[str, str]] = []
        for p in web_papers[:4]:
            rows.append(
                {
                    "Source": f"{p['title'][:65]} ({p['published']})",
                    "Origine": p.get("id", "arXiv"),
                    "Approche / Focus": p.get("summary", "")[:160] + "...",
                    "Apport Principal": "État de l'art externe & benchmark",
                }
            )
        per_doc_rows: dict[str, int] = {}
        for f in rag_findings:
            src = f["source"]
            if per_doc_rows.get(src, 0) >= 2:
                continue
            per_doc_rows[src] = per_doc_rows.get(src, 0) + 1
            rows.append(
                {
                    "Source": f"{f['title'][:60]} (p.{f['page']})",
                    "Origine": f"PDF Local ({src})",
                    "Approche / Focus": f["excerpt"][:180] + "...",
                    "Apport Principal": f"Pertinence RAG {f['score']:.2f}",
                }
            )

        citation_objs = _to_citation_objects(rag_findings)
        allowed_tags = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citation_objs)
        rag_context = "\n".join(
            f"<<< [Source: {f['source']}, p.{f['page']}] | Titre réel: {f['title']} >>>\n{f['excerpt']}"
            for f in rag_findings[:9]
        )
        web_context = (
            "\n".join(f"- [{p['id']}] {p['title']}: {p['summary']}" for p in web_papers[:4])
            if web_papers
            else "Aucune (mode PDF local strict : interdiction d'ajouter des sources externes)."
        )

        llm, _ = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)
        prompt = (
            f"Sujet de recherche : {state['topic']}\n"
            f"Mode effectif : {effective_mode}\n"
            f"Étiquettes autorisées : {allowed_tags or 'Aucune'}\n\n"
            f"Passages PDF récupérés :\n{rag_context or 'Aucun passage PDF.'}\n\n"
            f"Sources web arXiv :\n{web_context}\n\n"
            "Compare techniquement les approches uniquement à partir des mécanismes décrits dans les extraits "
            "(architecture, étapes d'indexation/recherche/correction, évaluation), sans phrases vagues ni titres inventés, "
            "et place OBLIGATOIREMENT la citation `[Source: nom_fichier.pdf, p.X]` à la fin de chaque phrase factuelle."
        )
        verified_critic, critic_audit = _invoke_with_citation_repair(
            llm,
            (
                "Tu es l'Agent 3 (Comparateur Technique & Vérificateur Critique). "
                "Rédige une analyse comparative rigoureuse fondée exclusivement sur les extraits fournis. "
                "N'invente aucun titre d'article, n'ajoute aucune source externe non fournie, "
                "et cite strictement `[Source: nom_fichier.pdf, p.X]` après chaque fait (ex: `... [Source: doc.pdf, p.1].`)."
            ),
            prompt,
            citation_objs,
        )

        # Conditional refinement if hybrid mode lacks web or RAG evidence on first pass
        insufficient = (
            effective_mode == "hybrid"
            and iteration < max_iter
            and (len(web_papers) == 0 or (store.stats()["total_documents"] > 0 and len(rag_findings) == 0))
        )

        return {
            "web_papers": web_papers,
            "comparative_rows": rows,
            "critic_feedback": verified_critic,
            "critic_audit": critic_audit,
            "needs_refinement": insufficient,
            "trace": [
                {
                    "agent": "Agent 3 — Comparateur & Vérificateur Critique",
                    "status": "refining" if insufficient else "completed",
                    "summary": (
                        f"Matrice comparative générée ({len(rows)} entrées croisées). "
                        + ("Relance de collecte demandée." if insufficient else "Couverture et cohérence validées.")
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
        effective_mode = state.get("effective_mode") or state.get("mode", "hybrid")
        rows = state.get("comparative_rows", [])
        web_papers = [] if effective_mode == "pdf_only" else state.get("web_papers", [])
        rag_findings = state.get("rag_findings", [])
        critic_feedback = state.get("critic_feedback", "")

        citation_objs = _to_citation_objects(rag_findings)
        allowed_tags = ", ".join(f"[Source: {c.source}, p.{c.page}]" for c in citation_objs)
        llm, status = get_chat_model(preferred_mode=state.get("preferred_provider"), settings=cfg)

        rag_blocks = "\n\n".join(
            f"<<< [Source: {f['source']}, p.{f['page']}] | Titre réel: {f['title']} >>>\n{f['excerpt']}"
            for f in rag_findings[:9]
        )
        web_blocks = (
            "\n".join(f"- {p['id']} ({p['published']}) {p['title']}: {p['summary']}" for p in web_papers[:4])
            if web_papers
            else "Aucune source externe autorisée (travail exclusif sur les PDF importés)."
        )

        synthesis_prompt = (
            f"Sujet : {topic}\n"
            f"Mode effectif : {effective_mode}\n"
            f"Citations autorisées : {allowed_tags or 'Aucune'}\n\n"
            f"Analyse critique vérifiée de l'Agent 3 :\n{critic_feedback}\n\n"
            f"Extraits PDF RAG complets :\n{rag_blocks or 'Aucun extrait PDF.'}\n\n"
            f"Articles arXiv :\n{web_blocks}\n\n"
            "Instructions impératives :\n"
            "1. Rédige les sections `## Résumé`, `## Analyse Technique des Approches` (avec mécanismes concrets tirés des extraits), "
            "`## Résultats & Comparaison` et `## Recommandations & Conclusion`.\n"
            "2. Appuie CHAQUE fait technique par la citation exacte `[Source: nom_fichier.pdf, p.X]` directement dans la phrase "
            "(ex: `La table de faits est reliée en 1:N aux dimensions [Source: doc.pdf, p.2].`).\n"
            "3. N'ajoute PAS de section Références à la fin (elle est générée automatiquement avec contrôle d'intégrité) "
            "et n'invente ni titres d'articles ni conclusions non démontrées par les extraits."
        )
        verified_narrative, writer_audit = _invoke_with_citation_repair(
            llm,
            (
                "Tu es l'Agent 4 (Rédacteur du Rapport Scientifique Final). "
                "Rédige une synthèse académique précise et techniquement détaillée en français, "
                "strictement ancrée dans les extraits fournis et incluant `[Source: nom_fichier.pdf, p.X]` après chaque fait."
            ),
            synthesis_prompt,
            citation_objs,
        )
        verified_critic = critic_feedback
        critic_audit = state.get("critic_audit") or {
            "total_inline_citations": 0,
            "verified_citations": 0,
            "fallback_refs_added": 0,
            "invalid_citations": [],
            "unsupported_claims": [],
        }
        total_cites = writer_audit["total_inline_citations"] + critic_audit.get("total_inline_citations", 0)
        verified_cites = writer_audit["verified_citations"] + critic_audit.get("verified_citations", 0)
        fallback_added = writer_audit.get("fallback_refs_added", 0) + critic_audit.get("fallback_refs_added", 0)
        invalid_cites = writer_audit["invalid_citations"] + critic_audit.get("invalid_citations", [])
        unsupported_claims = writer_audit.get("unsupported_claims", []) + critic_audit.get("unsupported_claims", [])
        all_verified = total_cites > 0 and verified_cites == total_cites and len(invalid_cites) == 0 and fallback_added == 0
        combined_audit = {
            "total_inline_citations": total_cites,
            "verified_citations": verified_cites,
            "fallback_refs_added": fallback_added,
            "invalid_citations": invalid_cites,
            "unsupported_claims": unsupported_claims,
            "all_verified": all_verified,
            "local_sources_only": len(web_papers) == 0,
            "pdf_export_blocked": not all_verified or len(invalid_cites) > 0,
        }

        # Build rich structured Markdown report combining verified narrative + comparative table + verified references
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

        refs_lines: list[str] = []
        for p in web_papers:
            refs_lines.append(
                f"- **{p['id']}** — *{p['title']}* ({p['published']}). [{p['url']}]({p['url']})"
            )
        seen_ref_pairs: set[tuple[str, int]] = set()
        for f in sorted(rag_findings, key=lambda x: (x["source"], x["page"])):
            pair = (str(f["source"]), int(f["page"]))
            if pair in seen_ref_pairs:
                continue
            seen_ref_pairs.add(pair)
            refs_lines.append(
                f"- **PDF Local** — *{f['title']}* (`{f['source']}`, p.{f['page']}, score `{f['score']:.2f}`)"
            )

        scope_label = "Corpus PDF Local Strict" if effective_mode == "pdf_only" else "Hybride (PDF + arXiv)"
        export_blocked = combined_audit["pdf_export_blocked"]
        integrity_line = (
            f"> **Contrôle d'intégrité des citations :** `{verified_cites}/{total_cites}` citations LLM vérifiées"
            + (f" *(+{fallback_added} référence(s) de secours auto-ajoutée(s) non comptées comme vérifiées)*" if fallback_added else "")
        )
        block_banner = (
            "\n> **Export PDF bloqué :** des citations invalides, non étayées ou manquantes ont été détectées "
            f"({len(invalid_cites)} anomalie(s)).\n"
            if export_blocked
            else ""
        )
        report_md = (
            f"# Rapport de Recherche Multi-Agents : {topic}\n\n"
            f"> Généré automatiquement par **ScholarMind AI** (LangGraph + RAG) — Mode : `{scope_label}` — Moteur : `{status.model_name}`\n\n"
            f"{integrity_line}\n"
            f"{block_banner}\n"
            f"{verified_narrative}\n\n"
            "## Tableau Comparatif des Travaux Analysés\n\n"
            + "\n".join(table_lines)
            + "\n\n## Analyse Critique & Validation\n\n"
            + f"{verified_critic}\n\n"
            + "## Références & Sources Traçables\n\n"
            + ("\n".join(refs_lines) if refs_lines else "- Aucune référence disponible.")
        )

        if export_blocked:
            return {
                "final_report_md": report_md,
                "report_pdf_path": "",
                "citation_audit": combined_audit,
                "trace": [
                    {
                        "agent": "Agent 4 — Rédacteur du Rapport Final",
                        "status": "blocked",
                        "summary": (
                            f"Export PDF bloqué : {verified_cites}/{total_cites} citations vérifiées, "
                            f"{len(invalid_cites)} invalide(s)/non étayée(s), fallback={fallback_added}."
                        ),
                        "timestamp": _now(),
                    }
                ],
            }

        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic.lower()).strip("_")[:40] or "rapport"
        pdf_path = cfg.reports_path / f"rapport_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        export_markdown_to_pdf(f"Rapport Scientifique : {topic}", report_md, pdf_path)

        return {
            "final_report_md": report_md,
            "report_pdf_path": str(pdf_path),
            "citation_audit": combined_audit,
            "trace": [
                {
                    "agent": "Agent 4 — Rédacteur du Rapport Final",
                    "status": "completed",
                    "summary": (
                        f"Vérification citations : {verified_cites}/{total_cites} validées avant export PDF "
                        f"({Path(pdf_path).name})."
                    ),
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
    workflow.add_edge("supervisor", "bibliographer")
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
        "effective_mode": mode,
        "preferred_provider": preferred_provider,
        "sub_queries": [],
        "web_papers": [],
        "wiki_context": {},
        "rag_findings": [],
        "comparative_rows": [],
        "critic_feedback": "",
        "critic_audit": {},
        "needs_refinement": False,
        "iteration": 0,
        "max_iterations": 2,
        "final_report_md": "",
        "report_pdf_path": "",
        "provider_info": {},
        "citation_audit": {},
        "trace": [],
    }
    config = {"configurable": {"thread_id": thread_id}}
    result = compiled.invoke(initial_state, config=config)
    return result

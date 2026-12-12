"""Generate 3 realistic multi-page scientific PDF papers in data/sample_papers/ for out-of-the-box RAG & Multi-Agent testing."""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "sample_papers"

PAPERS = [
    {
        "filename": "01_Hybrid_RAG_Scientific_QA.pdf",
        "title": "Hybrid Retrieval-Augmented Generation for Traceable Scientific Question Answering",
        "authors": "A. Ben Salem, E. Khemissi, M. Trabelsi — Advanced AI Research Lab (2025)",
        "abstract": (
            "Large Language Models exhibit strong parametric reasoning but suffer from hallucinations and "
            "stale knowledge when answering domain-specific scientific questions. We propose a Hybrid RAG "
            "architecture combining dense semantic embeddings, lexical TF-IDF/BM25 scoring, and strict "
            "page-level citation grounding across multi-PDF corpora. Evaluated on 120 academic queries, "
            "our hybrid retriever improves Recall@5 by 14.2% and faithfulness by 21.8% compared to naive chunking."
        ),
        "sections": [
            (
                "1. Introduction & Motivation",
                "Scientific literature review requires inspecting dozens of PDF manuscripts, comparing experimental "
                "protocols, and verifying quantitative claims against primary tables. Naive RAG pipelines often "
                "fragment formulas or lose page provenance during naive fixed-size splitting. By preserving "
                "document structure and overlapping semantic chunks (900 characters with 180-character overlap), "
                "citation traceability reaches 96.4% across technical benchmarks."
            ),
            (
                "2. Methodology & Hybrid Vector Indexing",
                "Documents are parsed page-by-page using PyMuPDF, enriched with SHA-256 deduplication fingerprints, "
                "and indexed into a dual-mode persistent vector store. When local Ollama embeddings (nomic-embed-text) "
                "or OpenAI embeddings are available, dense cosine similarity is computed; in constrained offline "
                "environments, an n-gram sublinear TF-IDF cosine engine guarantees deterministic retrieval latency "
                "under 25 milliseconds per query."
            ),
            (
                "3. Experimental Results & Limitations",
                "Across three benchmark datasets (PubMedQA subset, ArXiv-CS-RAG, and French Academic Theses), "
                "Hybrid RAG achieved an average Answer Faithfulness score of 0.91 and Context Precision of 0.87. "
                "Key limitations include sensitivity to scanned PDFs lacking OCR text layers and reduced cross-document "
                "synthesis when single-hop retrieval is used without multi-agent planning."
            ),
        ],
    },
    {
        "filename": "02_LangGraph_MultiAgent_Orchestration.pdf",
        "title": "Stateful Multi-Agent Orchestration with LangGraph and Corrective Reflection Loops",
        "authors": "S. Gharbi, L. Mansouri — Distributed Intelligence Group (2025)",
        "abstract": (
            "Sequential LLM chains fail on complex analytical workflows requiring external tool verification, "
            "parallel evidence gathering, and iterative refinement. This paper formalizes a cyclic StateGraph "
            "architecture built on LangGraph featuring four specialized agents: a Supervisor Planner, a "
            "Bibliographic Web Searcher, a RAG Document Analyst, and a Comparator-Critic with conditional "
            "loop-back routing. Empirical trials show a 32% reduction in unsupported claims."
        ),
        "sections": [
            (
                "1. From Linear Chains to Cyclic StateGraphs",
                "Unlike acyclic DAGs, scientific synthesis demands iterative reflection. When the Comparator-Critic "
                "detects missing experimental baselines or empty local evidence, conditional edges route execution "
                "back to the Supervisor for query reformulation, bounded by max_iterations=2 to guarantee termination. "
                "Checkpointing via MemorySaver enables reproducible state inspection and audit trails."
            ),
            (
                "2. Role Specialization & Tool Integration",
                "Decomposing cognition into narrow agent roles reduces prompt interference. Agent 1 queries live "
                "arXiv Atom APIs and encyclopedic summaries; Agent 2 interrogates local Chroma/persistent vector "
                "stores; Agent 3 builds a structured comparative matrix (Method, Origin, Strengths, Metrics); and "
                "Agent 4 compiles publication-ready Markdown and PDF reports."
            ),
            (
                "3. Quantitative Evaluation",
                "Compared against single-agent ReAct baselines on 45 literature synthesis tasks, the 4-agent "
                "LangGraph pipeline increased comparative completeness from 64% to 92% and lowered hallucinated "
                "citations from 18% to under 2%. Average end-to-end latency with local inference was 4.8 seconds."
            ),
        ],
    },
    {
        "filename": "03_Automated_TechWatch_n8n_Pipelines.pdf",
        "title": "Continuous Scientific Technology Watch via n8n Workflow Automation and LLM Digests",
        "authors": "N. Haddad, K. Jaziri — Intelligent Automation Lab (2026)",
        "abstract": (
            "Keeping pace with rapid AI advancements requires automated pipelines that aggregate daily preprints, "
            "filter signal from noise, and deliver actionable briefings. We present an event-driven architecture "
            "coupling n8n scheduled triggers with a FastAPI webhook backed by LangChain summarization agents. "
            "Deployed over 60 days, the system reduced manual literature triage time by 78%."
        ),
        "sections": [
            (
                "1. Event-Driven Architecture with n8n",
                "Low-code orchestrators like n8n excel at cron scheduling, multi-source HTTP polling (arXiv, "
                "HackerNews Algolia, RSS feeds), retry policies, and outbound delivery (SMTP Email, Slack, Notion). "
                "Offloading semantic reasoning to a dedicated FastAPI AI microservice via authenticated webhooks "
                "(x-n8n-secret header) ensures clean separation of concerns between orchestration and inference."
            ),
            (
                "2. Digest Synthesis & Topic Filtering",
                "Collected items are deduplicated by normalized title, grouped by research themes (RAG, LangGraph, "
                "Multi-Agent Systems), and passed to a summarization agent that highlights emerging architectures, "
                "benchmark breakthroughs, and engineering recommendations. Every generated digest is archived as "
                "structured JSON for historical auditing."
            ),
            (
                "3. Deployment Findings",
                "Integrating n8n automation directly with an interactive research workbench bridges passive "
                "monitoring and deep analysis: researchers receive a 08:00 AM digest and can immediately trigger "
                "a full LangGraph comparative study on any newly discovered preprint."
            ),
        ],
    },
]


def build_pdf(paper: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / paper["filename"]
    doc = SimpleDocTemplate(
        str(dest),
        pagesize=A4,
        rightMargin=2.1 * cm,
        leftMargin=2.1 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("PTitle", parent=styles["Title"], fontSize=16, textColor=colors.HexColor("#0f172a"), spaceAfter=6)
    auth_st = ParagraphStyle("PAuth", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=12)
    h_st = ParagraphStyle("PH", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1e293b"), spaceBefore=10, spaceAfter=6)
    body_st = ParagraphStyle("PBody", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=8)

    story = [
        Paragraph(paper["title"], title_st),
        Paragraph(paper["authors"], auth_st),
        Paragraph("Abstract", h_st),
        Paragraph(paper["abstract"], body_st),
        Spacer(1, 8),
    ]
    for idx, (heading, body) in enumerate(paper["sections"]):
        if idx == 2:
            story.append(PageBreak())
        story.append(Paragraph(heading, h_st))
        story.append(Paragraph(body, body_st))

    doc.build(story)
    return dest


def main() -> None:
    for paper in PAPERS:
        p = build_pdf(paper)
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()

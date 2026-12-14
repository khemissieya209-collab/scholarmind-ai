"""End-to-end automated test suite for ScholarMind AI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scholarmind.agents.graph import _prefers_local_pdfs_only, get_graph_mermaid, run_research_pipeline
from scholarmind.api.server import create_app
from scholarmind.config import Settings
from scholarmind.rag.pdf_loader import load_and_chunk_pdf
from scholarmind.rag.rag_chain import SourceCitation, answer_question, verify_inline_citations
from scholarmind.rag.vector_store import HybridPersistentVectorStore

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_papers"


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide isolated data/vector directories per test run."""
    data_dir = tmp_path / "data"
    vector_dir = data_dir / "vectorstore"
    cfg = Settings(
        scholarmind_llm_provider="local",
        n8n_webhook_secret="pytest-webhook-secret",
        scholarmind_data_dir=str(data_dir),
        scholarmind_vector_dir=str(vector_dir),
    )
    cfg.ensure_directories()
    # Copy sample PDFs into isolated sample_papers dir
    for pdf in SAMPLE_DIR.glob("*.pdf"):
        (cfg.sample_papers_path / pdf.name).write_bytes(pdf.read_bytes())
    return cfg


def test_pdf_loader_and_chunking() -> None:
    pdfs = sorted(SAMPLE_DIR.glob("*.pdf"))
    assert len(pdfs) == 3
    extracted = load_and_chunk_pdf(pdfs[0])
    assert extracted.num_pages >= 2
    assert len(extracted.chunks) >= 2
    assert all("page" in c.metadata and "source" in c.metadata for c in extracted.chunks)


def test_vector_store_ingest_persist_and_search(isolated_settings: Settings) -> None:
    store = HybridPersistentVectorStore(isolated_settings.vector_path, settings=isolated_settings)
    sample_pdf = sorted(isolated_settings.sample_papers_path.glob("*.pdf"))[0]

    info1 = store.ingest_pdf(sample_pdf)
    info2 = store.ingest_pdf(sample_pdf)  # Deduplication check
    assert info1.doc_id == info2.doc_id
    assert store.stats()["total_documents"] == 1

    # Reload from disk
    reloaded = HybridPersistentVectorStore(isolated_settings.vector_path, settings=isolated_settings)
    assert reloaded.stats()["total_documents"] == 1
    results = reloaded.similarity_search_with_score("parametric non-parametric memory retrieval", k=3)
    assert len(results) >= 1
    assert results[0][1] > 0.0

    assert reloaded.delete_document(info1.doc_id) is True
    assert reloaded.stats()["total_documents"] == 0


def test_rag_answer_with_citations(isolated_settings: Settings) -> None:
    store = HybridPersistentVectorStore(isolated_settings.vector_path, settings=isolated_settings)
    for pdf in sorted(isolated_settings.sample_papers_path.glob("*.pdf")):
        store.ingest_pdf(pdf)

    # Multi-PDF balanced retrieval should cover all 3 sample papers when k >= 3
    multi_hits = store.similarity_search_with_score(
        "Compare Retrieval-Augmented Generation, Gao survey, and Corrective RAG",
        k=6,
    )
    distinct_sources = {doc.metadata["source"] for doc, _ in multi_hits}
    assert len(distinct_sources) == 3

    ans = answer_question(
        "How does Retrieval-Augmented Generation combine parametric and non-parametric memory?",
        top_k=4,
        preferred_provider="local",
        vector_store=store,
        settings=isolated_settings,
    )
    assert ans.answer
    assert len(ans.citations) >= 1
    assert ans.citation_check.get("all_verified") is True
    assert ans.provider is not None and ans.provider.mode == "local"

    # Inline citation verifier must flag hallucinated page numbers AND ungrounded claims
    real_excerpt = "Retrieval-Augmented Generation combines parametric seq2seq memory with dense Wikipedia index."
    checked_text, audit = verify_inline_citations(
        "La mémoire paramétrique seq2seq est combinée à un index dense [Source: a.pdf, p.2] et erreur [Source: a.pdf, p.99].",
        [SourceCitation(source="a.pdf", title="A", page=2, score=0.9, excerpt=real_excerpt)],
    )
    assert "[Source: a.pdf, p.2]" in checked_text
    assert "[Citation à vérifier: a.pdf, p.99]" in checked_text
    assert audit["verified_citations"] == 1
    assert audit["all_verified"] is False

    # Claim completely unrelated to the cited excerpt must be flagged as unsupported
    unsupported_txt, unsupported_audit = verify_inline_citations(
        "Les batteries au lithium atteignent 98.5% d'autonomie électrique [Source: a.pdf, p.2].",
        [SourceCitation(source="a.pdf", title="A", page=2, score=0.9, excerpt=real_excerpt)],
    )
    assert "[Citation non étayée: a.pdf, p.2]" in unsupported_txt
    assert len(unsupported_audit["unsupported_claims"]) == 1
    assert unsupported_audit["all_verified"] is False

    # Fallback references appended automatically must never count as LLM-verified citations
    fb_txt, fb_audit = verify_inline_citations(
        "Réponse sans aucune citation générée par le modèle.",
        [SourceCitation(source="a.pdf", title="A", page=2, score=0.9, excerpt=real_excerpt)],
        append_fallback_refs=True,
    )
    assert "ajout automatique" in fb_txt
    assert fb_audit["total_inline_citations"] == 0
    assert fb_audit["verified_citations"] == 0
    assert fb_audit["fallback_refs_added"] == 1
    assert fb_audit["all_verified"] is False


def test_langgraph_multi_agent_pipeline(isolated_settings: Settings) -> None:
    store = HybridPersistentVectorStore(isolated_settings.vector_path, settings=isolated_settings)
    for pdf in sorted(isolated_settings.sample_papers_path.glob("*.pdf")):
        store.ingest_pdf(pdf)

    mermaid = get_graph_mermaid(settings=isolated_settings)
    assert "supervisor" in mermaid
    assert "report_writer" in mermaid

    result = run_research_pipeline(
        topic="Hybrid RAG and LangGraph Multi-Agent Systems",
        mode="hybrid",
        preferred_provider="local",
        thread_id="pytest-thread-1",
        vector_store=store,
        settings=isolated_settings,
    )
    assert len(result["trace"]) >= 5
    assert len(result["comparative_rows"]) >= 1
    assert "## Tableau Comparatif" in result["final_report_md"]
    assert result["citation_audit"].get("total_inline_citations", 0) >= 1
    pdf_path = Path(result["report_pdf_path"])
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000

    # Prompt asking specifically for imported PDFs must strictly block external arXiv sources even if mode='hybrid'
    strict_pdf_result = run_research_pipeline(
        topic="Compare Naive RAG, Advanced RAG et Corrective RAG en utilisant les trois articles PDF importés.",
        mode="hybrid",
        preferred_provider="local",
        thread_id="pytest-thread-pdf-strict",
        vector_store=store,
        settings=isolated_settings,
    )
    assert strict_pdf_result["effective_mode"] == "pdf_only"
    assert strict_pdf_result["web_papers"] == []
    assert len(strict_pdf_result["trace"]) >= 5
    assert strict_pdf_result["citation_audit"].get("local_sources_only") is True
    assert strict_pdf_result["citation_audit"].get("all_verified") is True

    # Diverse phrasings for strict local PDF detection
    assert _prefers_local_pdfs_only("Analyse basée uniquement sur les documents fournis.") is True
    assert _prefers_local_pdfs_only("Compare les méthodes sans chercher sur arXiv ni sur le Web.") is True
    assert _prefers_local_pdfs_only("Synthèse exclusivement à partir de nos fichiers chargés.") is True
    assert _prefers_local_pdfs_only("Use local PDFs only with no external sources.") is True
    assert _prefers_local_pdfs_only("Hybrid RAG and LangGraph Multi-Agent Systems") is False


def test_report_writer_blocks_pdf_export_on_invalid_citations(
    isolated_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from scholarmind.llm.provider import ProviderStatus

    class BadCitationChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "bad-citation-test"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Affirmation non sourcée correctement [Source: hallucinated_paper.pdf, p.99]."
                        )
                    )
                ]
            )

    store = HybridPersistentVectorStore(isolated_settings.vector_path, settings=isolated_settings)
    for pdf in sorted(isolated_settings.sample_papers_path.glob("*.pdf")):
        store.ingest_pdf(pdf)

    monkeypatch.setattr(
        "scholarmind.agents.graph.get_chat_model",
        lambda **kwargs: (BadCitationChatModel(), ProviderStatus("local", "bad-citation-test", True, "test")),
    )

    blocked_result = run_research_pipeline(
        topic="Analyse basée uniquement sur les PDF chargés",
        mode="pdf_only",
        preferred_provider="local",
        thread_id="pytest-thread-blocked",
        vector_store=store,
        settings=isolated_settings,
    )
    assert blocked_result["report_pdf_path"] == ""
    assert blocked_result["citation_audit"]["pdf_export_blocked"] is True
    assert blocked_result["citation_audit"]["all_verified"] is False
    assert len(blocked_result["citation_audit"]["invalid_citations"]) >= 1
    assert blocked_result["trace"][-1]["status"] == "blocked"


def test_fastapi_endpoints_and_n8n_webhook(isolated_settings: Settings) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "ScholarMind AI" in home.text

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    load_res = client.post("/api/v1/documents/load-samples")
    assert load_res.status_code == 200
    assert load_res.json()["stats"]["total_documents"] == 3

    rag_res = client.post(
        "/api/v1/rag/ask",
        json={"question": "Quelles sont les métriques Hybrid RAG ?", "top_k": 3, "preferred_provider": "local"},
    )
    assert rag_res.status_code == 200
    assert len(rag_res.json()["citations"]) >= 1

    agent_res = client.post(
        "/api/v1/agents/research",
        json={"topic": "RAG and LangGraph", "mode": "pdf_only", "preferred_provider": "local"},
    )
    assert agent_res.status_code == 200
    pdf_url = agent_res.json()["report_pdf_url"]
    assert pdf_url.startswith("/api/v1/reports/")
    assert client.get(pdf_url).status_code == 200
    assert client.get("/api/v1/reports/.gitkeep").status_code == 404
    assert client.get("/api/v1/reports/..").status_code == 404

    # Fail-closed check when N8N_WEBHOOK_SECRET is unconfigured
    unconfigured_cfg = Settings(
        scholarmind_llm_provider="local",
        n8n_webhook_secret="",
        scholarmind_data_dir=isolated_settings.scholarmind_data_dir,
        scholarmind_vector_dir=isolated_settings.scholarmind_vector_dir,
    )
    unconfigured_client = TestClient(create_app(settings=unconfigured_cfg))
    assert unconfigured_client.post(
        "/api/v1/veille/webhook",
        json={"topics": ["RAG"], "trigger_source": "n8n_scheduled_workflow", "preferred_provider": "local"},
        headers={"x-n8n-secret": "anything"},
    ).status_code == 503

    # n8n webhook auth failure on invalid secret OR missing secret regardless of trigger_source
    bad_n8n = client.post(
        "/api/v1/veille/webhook",
        json={"topics": ["RAG"], "trigger_source": "n8n_scheduled_workflow", "preferred_provider": "local"},
        headers={"x-n8n-secret": "wrong-secret"},
    )
    assert bad_n8n.status_code == 401

    bypass_attempt = client.post(
        "/api/v1/veille/webhook",
        json={"topics": ["RAG"], "trigger_source": "dashboard_simulator", "preferred_provider": "local"},
    )
    assert bypass_attempt.status_code == 401

    # Valid n8n webhook execution with external_items
    ok_n8n = client.post(
        "/api/v1/veille/webhook",
        json={
            "topics": ["RAG", "LangGraph"],
            "trigger_source": "n8n_scheduled_workflow",
            "preferred_provider": "local",
            "external_items": [
                {"title": "Item 1", "source": "arXiv (n8n)", "published": "2026-12-13", "url": "https://arxiv.org/abs/1", "summary": "Summary 1"},
                {"title": "Item 2", "source": "arXiv (n8n)", "published": "2026-12-13", "url": "https://arxiv.org/abs/2", "summary": "Summary 2"},
                {"title": "Item 3", "source": "HackerNews (n8n)", "published": "2026-12-13", "url": "https://news.ycombinator.com/1", "summary": "Summary 3"},
            ],
        },
        headers={"x-n8n-secret": isolated_settings.n8n_webhook_secret},
    )
    assert ok_n8n.status_code == 200
    assert ok_n8n.json()["digest_id"].startswith("digest_")
    assert len(ok_n8n.json()["items"]) == 3

    # Upload validation: fake PDF bytes -> 400; oversized -> 413
    fake_pdf = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("fake.pdf", b"not a valid pdf header", "application/pdf"))],
    )
    assert fake_pdf.status_code == 400

    big_pdf = client.post(
        "/api/v1/documents/upload",
        files=[("files", ("huge.pdf", b"%PDF-1.4\n" + b"0" * (26 * 1024 * 1024), "application/pdf"))],
    )
    assert big_pdf.status_code == 413

    wf_res = client.get("/api/v1/veille/workflow-json")
    assert wf_res.status_code == 200
    assert "nodes" in wf_res.json()

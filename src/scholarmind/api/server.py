"""FastAPI REST Backend & Modern Web UI Server for ScholarMind AI."""

from __future__ import annotations

import hmac
import json
import shutil
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Literal

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB per uploaded PDF
MAX_UPLOAD_FILES = 20
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming read cap


def _safe_pdf_filename(raw_name: str | None) -> str:
    """Normalize uploaded PDF names safely across Windows and POSIX separators."""
    if not raw_name:
        return ""
    return Path(PureWindowsPath(raw_name).name).name.strip()


async def _read_upload_limited(upload: UploadFile, max_bytes: int, filename: str) -> bytes:
    """Read an upload incrementally to reject oversized payloads without exhausting RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Fichier trop volumineux ({filename} > 25 Mo).",
            )
        chunks.append(chunk)
    return b"".join(chunks)

from scholarmind import __version__
from scholarmind.agents.graph import get_graph_mermaid, run_research_pipeline
from scholarmind.config import BASE_DIR, Settings, get_settings
from scholarmind.llm.provider import resolve_provider_status
from scholarmind.rag.rag_chain import answer_question
from scholarmind.rag.vector_store import get_vector_store
from scholarmind.veille.tech_watch import list_digests, run_tech_watch


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=12)
    doc_ids: list[str] | None = None
    preferred_provider: str = "auto"


class MultiAgentResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3)
    mode: Literal["hybrid", "pdf_only", "web_only"] = "hybrid"
    preferred_provider: str = "auto"


class VeilleWebhookRequest(BaseModel):
    topics: list[str] = Field(default_factory=lambda: ["RAG", "LangGraph", "Multi-Agent Systems"])
    trigger_source: str = "n8n_webhook"
    preferred_provider: str = "auto"
    external_items: list[dict] | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the ScholarMind AI FastAPI application."""
    cfg = settings or get_settings()
    app = FastAPI(
        title="ScholarMind AI API",
        description="Plateforme Multi-Agents de Recherche Scientifique, RAG Multi-PDF et Veille Technologique (LangChain, LangGraph, n8n)",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    web_index = Path(__file__).resolve().parents[1] / "web" / "index.html"
    n8n_workflow_file = BASE_DIR / "n8n" / "tech_watch_workflow.json"

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not web_index.exists():
            return HTMLResponse("<h1>ScholarMind AI</h1><p>Interface web en cours de chargement...</p>")
        return HTMLResponse(web_index.read_text(encoding="utf-8"))

    @app.get("/api/v1/health")
    def health(provider: str = "auto") -> dict:
        store = get_vector_store(cfg)
        status = resolve_provider_status(preferred_mode=provider, settings=cfg)
        return {
            "status": "ok",
            "version": __version__,
            "provider": asdict(status),
            "vector_store": store.stats(),
        }

    @app.get("/api/v1/documents")
    def list_documents() -> dict:
        store = get_vector_store(cfg)
        docs = [asdict(d) for d in store.list_documents()]
        return {"documents": docs, "stats": store.stats()}

    @app.post("/api/v1/documents/upload")
    async def upload_documents(files: list[UploadFile] = File(...)) -> dict:
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Trop de fichiers envoyés simultanément (max {MAX_UPLOAD_FILES}).",
            )
        store = get_vector_store(cfg)
        indexed = []
        for upload in files:
            safe_name = _safe_pdf_filename(upload.filename)
            if not safe_name or safe_name in (".", "..") or not safe_name.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"Fichier non PDF ignoré : {upload.filename}")
            content = await _read_upload_limited(upload, MAX_PDF_BYTES, safe_name)
            if not content:
                raise HTTPException(status_code=400, detail=f"Fichier PDF vide : {safe_name}")
            if not content.lstrip()[:16].startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Contenu PDF invalide (en-tête %PDF manquant) : {safe_name}",
                )
            dest = cfg.uploads_path / safe_name
            dest.write_bytes(content)
            try:
                info = store.ingest_pdf(dest)
            except Exception as exc:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Impossible d'analyser le PDF '{safe_name}' : {exc}",
                ) from exc
            if info.num_chunks == 0:
                store.delete_document(info.doc_id)
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Le PDF '{safe_name}' ne contient aucun texte exploitable.",
                )
            indexed.append(asdict(info))
        return {"indexed": indexed, "stats": store.stats()}

    @app.post("/api/v1/documents/load-samples")
    def load_sample_documents() -> dict:
        sample_pdfs = sorted(cfg.sample_papers_path.glob("*.pdf"))
        if not sample_pdfs:
            raise HTTPException(status_code=404, detail="Aucun article exemple trouvé dans data/sample_papers.")
        store = get_vector_store(cfg)
        indexed = [asdict(store.ingest_pdf(pdf)) for pdf in sample_pdfs]
        return {"indexed": indexed, "stats": store.stats()}

    @app.delete("/api/v1/documents")
    def clear_documents() -> dict:
        store = get_vector_store(cfg)
        store.clear()
        return {"cleared": True, "stats": store.stats()}

    @app.delete("/api/v1/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict:
        store = get_vector_store(cfg)
        removed = store.delete_document(doc_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' introuvable.")
        return {"deleted": doc_id, "stats": store.stats()}

    @app.post("/api/v1/rag/ask")
    def rag_ask(payload: RAGQueryRequest) -> dict:
        store = get_vector_store(cfg)
        result = answer_question(
            question=payload.question,
            top_k=payload.top_k,
            doc_ids=payload.doc_ids,
            preferred_provider=payload.preferred_provider,
            vector_store=store,
            settings=cfg,
        )
        return {
            "question": result.question,
            "answer": result.answer,
            "citations": [asdict(c) for c in result.citations],
            "provider": asdict(result.provider) if result.provider else None,
            "citation_check": result.citation_check,
        }

    @app.get("/api/v1/agents/graph")
    def get_langgraph_diagram() -> dict:
        return {"mermaid": get_graph_mermaid(settings=cfg)}

    @app.post("/api/v1/agents/research")
    def run_multi_agent_research(payload: MultiAgentResearchRequest) -> dict:
        store = get_vector_store(cfg)
        state = run_research_pipeline(
            topic=payload.topic,
            mode=payload.mode,
            preferred_provider=payload.preferred_provider,
            vector_store=store,
            settings=cfg,
        )
        pdf_name = Path(state["report_pdf_path"]).name if state.get("report_pdf_path") else ""
        return {
            "topic": state["topic"],
            "mode": state["mode"],
            "effective_mode": state.get("effective_mode", state["mode"]),
            "sub_queries": state["sub_queries"],
            "web_papers": state["web_papers"],
            "rag_findings": state["rag_findings"],
            "comparative_rows": state["comparative_rows"],
            "critic_feedback": state["critic_feedback"],
            "final_report_md": state["final_report_md"],
            "report_pdf_filename": pdf_name,
            "report_pdf_url": f"/api/v1/reports/{pdf_name}" if pdf_name else "",
            "provider_info": state["provider_info"],
            "citation_audit": state.get("citation_audit", {}),
            "trace": state["trace"],
        }

    @app.get("/api/v1/reports/{filename}")
    def download_report(filename: str) -> FileResponse:
        safe_name = _safe_pdf_filename(filename)
        if not safe_name or safe_name != filename or not safe_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=404, detail="Rapport PDF introuvable.")
        reports_root = cfg.reports_path.resolve()
        target = (reports_root / safe_name).resolve()
        if target.parent != reports_root or not target.is_file():
            raise HTTPException(status_code=404, detail="Rapport PDF introuvable.")
        return FileResponse(path=target, media_type="application/pdf", filename=safe_name)

    @app.post("/api/v1/veille/run")
    def veille_dashboard_run(payload: VeilleWebhookRequest) -> dict:
        """Internal endpoint used by the local web dashboard to trigger tech watch."""
        digest = run_tech_watch(
            topics=payload.topics,
            trigger_source="dashboard_ui",
            preferred_provider=payload.preferred_provider,
            external_items=payload.external_items,
            settings=cfg,
        )
        return digest.to_dict()

    @app.post("/api/v1/veille/webhook")
    def veille_webhook(
        payload: VeilleWebhookRequest,
        x_n8n_secret: str | None = Header(default=None),
    ) -> dict:
        """Authenticated webhook endpoint for n8n and external automation callers."""
        expected_secret = (cfg.n8n_webhook_secret or "").strip()
        if not expected_secret:
            raise HTTPException(
                status_code=503,
                detail="Webhook n8n non configuré : définissez N8N_WEBHOOK_SECRET dans .env.",
            )
        if not x_n8n_secret or not hmac.compare_digest(x_n8n_secret, expected_secret):
            raise HTTPException(status_code=401, detail="En-tête x-n8n-secret manquant ou invalide.")
        digest = run_tech_watch(
            topics=payload.topics,
            trigger_source=payload.trigger_source,
            preferred_provider=payload.preferred_provider,
            external_items=payload.external_items,
            settings=cfg,
        )
        return digest.to_dict()

    @app.get("/api/v1/veille/history")
    def veille_history() -> dict:
        return {"digests": list_digests(settings=cfg)}

    @app.delete("/api/v1/veille/history")
    def clear_veille_history() -> dict:
        removed = 0
        for f in cfg.veille_path.glob("digest_*.json"):
            f.unlink(missing_ok=True)
            removed += 1
        return {"cleared": removed}

    @app.get("/api/v1/veille/workflow-json")
    def get_n8n_workflow() -> JSONResponse:
        if not n8n_workflow_file.exists():
            raise HTTPException(status_code=404, detail="Workflow n8n introuvable.")
        data = json.loads(n8n_workflow_file.read_text(encoding="utf-8"))
        return JSONResponse(content=data)

    return app


app = create_app()

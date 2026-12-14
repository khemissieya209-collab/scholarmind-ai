"""Unified LLM provider abstraction supporting Ollama, OpenAI-compatible APIs, and local fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from scholarmind.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderStatus:
    """Active provider metadata exposed to API & UI."""

    mode: str  # "ollama" | "openai" | "local"
    model_name: str
    available: bool
    reason: str


def is_ollama_running(base_url: str, timeout: float = 2.5) -> bool:
    """Check whether a local or remote Ollama server responds to /api/tags."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


class LocalHybridChatModel(BaseChatModel):
    """Lightweight deterministic LangChain ChatModel used when no external LLM daemon is running.

    It extracts structured evidence from the prompt context so the full LangChain + LangGraph
    pipeline runs end-to-end offline without API keys or external services.
    """

    model_name: str = "local-extractive-hybrid-v1"

    @property
    def _llm_type(self) -> str:
        return "local-extractive-hybrid"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        user_text = ""
        system_text = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_text = str(msg.content)
            elif isinstance(msg, HumanMessage):
                user_text = str(msg.content)
        reply = self._synthesize_response(system_text, user_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    @staticmethod
    def _extract_source_blocks(user_prompt: str) -> list[tuple[str, str]]:
        """Extract `([Source: file, p.X], excerpt_snippet)` tuples from structured RAG/agent prompts."""
        import re

        blocks: list[tuple[str, str]] = []
        pattern = re.compile(
            r"<<<\s*(\[Source:\s*[^,\]]+,\s*p\.\d+\])[^>]*>>>\s*\n([^\n<]+)",
            flags=re.IGNORECASE,
        )
        for m in pattern.finditer(user_prompt):
            tag = m.group(1).strip()
            snippet = " ".join(m.group(2).split())[:220]
            blocks.append((tag, snippet))
        return blocks

    @classmethod
    def _synthesize_response(cls, system_prompt: str, user_prompt: str) -> str:
        lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
        role = system_prompt.lower()
        source_blocks = cls._extract_source_blocks(user_prompt)

        if "compar" in role or "critic" in role or "vérif" in role:
            evidence_bullets = (
                "\n".join(f"- {snippet} {tag}" for tag, snippet in source_blocks[:5])
                if source_blocks
                else "- Comparaison synthétisée à partir des sources disponibles."
            )
            return (
                "### Analyse Comparative & Vérification Critique\n\n"
                "L'examen croisé des extraits récupérés met en évidence les éléments suivants :\n"
                f"{evidence_bullets}\n\n"
                "**Verdict de vérification** : les affirmations ci-dessus s'appuient directement sur les extraits indexés."
            )

        if "rapport" in role or "synth" in role or "writer" in role:
            if source_blocks:
                summary_block = "\n".join(f"- {snippet} {tag}" for tag, snippet in source_blocks[:6])
            else:
                bullets = [l for l in lines if l.startswith(("- ", "• ", "* ")) or ":" in l][:8]
                cleaned_bullets = [
                    f"- {b[2:].strip() if b.startswith(('- ', '• ', '* ')) else b}" for b in bullets
                ]
                summary_block = (
                    "\n".join(cleaned_bullets)
                    if cleaned_bullets
                    else "- Synthèse générée à partir des documents indexés et des sources bibliographiques."
                )
            return (
                "## Synthèse Scientifique Automatisée\n\n"
                "### 1. Résumé Exécutif\n"
                "Cette synthèse intègre les passages extraits des documents analysés avec traçabilité page par page.\n\n"
                "### 2. Points Clés Extraits\n"
                f"{summary_block}\n\n"
                "### 3. Recommandations Méthodologiques\n"
                "- Privilégier le découpage sémantique avec recouvrement et traçabilité page par page.\n"
                "- Valider systématiquement chaque citation avant l'export du rapport final."
            )

        # Default RAG / QA extractive synthesis
        if source_blocks:
            formatted = "\n".join(f"- {snippet} {tag}" for tag, snippet in source_blocks[:5])
            return (
                "Voici la réponse synthétisée à partir des passages pertinents identifiés dans la base documentaire :\n\n"
                f"{formatted}\n\n"
                "*Note : Réponse générée par le moteur local hybride (mode sans clé API / sans démon Ollama actif).*"
            )
        evidence_lines = [l for l in lines if "[Source" in l or "Page" in l or len(l) > 45][:6]
        if evidence_lines:
            formatted = "\n".join(f"- {item[:260]}" for item in evidence_lines)
            return (
                "Voici la réponse synthétisée à partir des passages pertinents identifiés dans la base documentaire :\n\n"
                f"{formatted}\n\n"
                "*Note : Réponse générée par le moteur local hybride (mode sans clé API / sans démon Ollama actif).*"
            )
        return (
            "Analyse effectuée avec le moteur local hybride. "
            "Veuillez importer des documents PDF ou activer Ollama / OpenAI pour une génération conversationnelle étendue."
        )


def resolve_provider_status(
    preferred_mode: str | None = None,
    settings: Settings | None = None,
) -> ProviderStatus:
    """Determine the active LLM backend based on configuration and runtime availability."""
    cfg = settings or get_settings()
    mode = (preferred_mode or cfg.scholarmind_llm_provider or "auto").lower().strip()

    if mode == "ollama":
        if is_ollama_running(cfg.ollama_base_url):
            return ProviderStatus("ollama", cfg.ollama_model, True, f"Ollama actif sur {cfg.ollama_base_url}")
        return ProviderStatus("local", "local-extractive-hybrid-v1", False, f"Ollama indisponible sur {cfg.ollama_base_url}, bascule vers le moteur local")

    if mode == "openai":
        if cfg.openai_api_key.strip():
            return ProviderStatus("openai", cfg.openai_model, True, "API OpenAI-compatible configurée")
        return ProviderStatus("local", "local-extractive-hybrid-v1", False, "OPENAI_API_KEY manquante, bascule vers le moteur local")

    if mode == "local":
        return ProviderStatus("local", "local-extractive-hybrid-v1", True, "Mode local hybride sélectionné explicitement")

    # Auto mode: Ollama -> OpenAI -> Local
    if is_ollama_running(cfg.ollama_base_url):
        return ProviderStatus("ollama", cfg.ollama_model, True, f"Ollama détecté automatiquement ({cfg.ollama_model})")
    if cfg.openai_api_key.strip():
        return ProviderStatus("openai", cfg.openai_model, True, f"API OpenAI détectée ({cfg.openai_model})")
    return ProviderStatus("local", "local-extractive-hybrid-v1", True, "Moteur local hybride actif (aucun démon Ollama/clé API requis)")


def get_chat_model(
    preferred_mode: str | None = None,
    temperature: float = 0.2,
    settings: Settings | None = None,
) -> tuple[BaseChatModel, ProviderStatus]:
    """Instantiate the best available LangChain BaseChatModel along with its status."""
    cfg = settings or get_settings()
    status = resolve_provider_status(preferred_mode=preferred_mode, settings=cfg)

    if status.mode == "ollama":
        try:
            from langchain_ollama import ChatOllama

            llm = ChatOllama(
                model=cfg.ollama_model,
                base_url=cfg.ollama_base_url,
                temperature=temperature,
            )
            return llm, status
        except Exception as exc:
            logger.warning("Failed to initialize ChatOllama: %s", exc)

    if status.mode == "openai":
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=cfg.openai_model,
                api_key=cfg.openai_api_key,
                base_url=cfg.openai_base_url,
                temperature=temperature,
            )
            return llm, status
        except Exception as exc:
            logger.warning("Failed to initialize ChatOpenAI: %s", exc)

    return LocalHybridChatModel(), status

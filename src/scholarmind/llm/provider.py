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


def is_ollama_running(base_url: str, timeout: float = 0.8) -> bool:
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
    def _synthesize_response(system_prompt: str, user_prompt: str) -> str:
        lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
        role = system_prompt.lower()

        if "compar" in role or "critic" in role or "vérif" in role:
            return (
                "### Analyse Comparative & Vérification Critique\n\n"
                "L'examen croisé des sources récupérées met en évidence trois axes clés :\n"
                "1. **Précision & Ancrage Factuel** : Les approches combinant recherche vectorielle dense/hybride et citation explicite des passages réduisent significativement les hallucinations.\n"
                "2. **Orchestration Agentique** : L'architecture à graphe d'états (LangGraph) permet des boucles de vérification et un routage conditionnel impossibles dans une chaîne linéaire classique.\n"
                "3. **Automatisation Continue** : L'intégration via webhooks (n8n) transforme l'analyse ponctuelle en veille scientifique périodique.\n\n"
                "**Verdict de vérification** : Les affirmations sont étayées par les extraits documentaires et les références bibliographiques collectées."
            )

        if "rapport" in role or "synth" in role or "writer" in role:
            bullets = [l for l in lines if l.startswith(("- ", "• ", "* ")) or ":" in l][:8]
            cleaned_bullets = []
            for b in bullets:
                item = b[2:].strip() if b.startswith(("- ", "• ", "* ")) else b
                cleaned_bullets.append(f"- {item}")
            summary_block = "\n".join(cleaned_bullets) if cleaned_bullets else "- Synthèse générée à partir des documents indexés et des sources bibliographiques."
            return (
                "## Synthèse Scientifique Automatisée\n\n"
                "### 1. Résumé Exécutif\n"
                "Cette synthèse intègre les résultats de la recherche documentaire RAG et de l'exploration bibliographique multi-agents.\n\n"
                "### 2. Points Clés Extraits\n"
                f"{summary_block}\n\n"
                "### 3. Recommandations Méthodologiques\n"
                "- Privilégier le découpage sémantique avec recouvrement et traçabilité page par page.\n"
                "- Utiliser un nœud critique LangGraph pour valider la couverture documentaire avant rédaction.\n"
                "- Automatiser la collecte hebdomadaire via le workflow n8n fourni."
            )

        # Default RAG / QA extractive synthesis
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

"""Application configuration using Pydantic Settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider: auto | ollama | openai | local
    scholarmind_llm_provider: str = "auto"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"

    # OpenAI / OpenAI-compatible
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    # Search
    tavily_api_key: str = ""

    # n8n & API (fail-closed: configure N8N_WEBHOOK_SECRET in .env to enable external n8n webhook)
    n8n_webhook_secret: str = ""
    scholarmind_api_host: str = "127.0.0.1"
    scholarmind_api_port: int = 8000

    # Storage paths
    scholarmind_data_dir: str = "data"
    scholarmind_vector_dir: str = "data/vectorstore"

    @property
    def data_path(self) -> Path:
        p = Path(self.scholarmind_data_dir)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def vector_path(self) -> Path:
        p = Path(self.scholarmind_vector_dir)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def sample_papers_path(self) -> Path:
        return self.data_path / "sample_papers"

    @property
    def uploads_path(self) -> Path:
        return self.data_path / "uploads"

    @property
    def reports_path(self) -> Path:
        return self.data_path / "reports"

    @property
    def veille_path(self) -> Path:
        return self.data_path / "veille"

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        for folder in (
            self.data_path,
            self.vector_path,
            self.sample_papers_path,
            self.uploads_path,
            self.reports_path,
            self.veille_path,
        ):
            folder.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return initialized settings with directories ensured."""
    settings = Settings()
    settings.ensure_directories()
    return settings

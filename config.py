"""
Centralized configuration for PaperPilot.
Loads environment variables safely and exposes typed application settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
import os
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from dotenv import load_dotenv

# Load .env from project root if present
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    pdf_dir: Path = BASE_DIR / "data" / "pdfs"
    cache_dir: Path = BASE_DIR / "data" / "cache"
    chroma_dir: Path = BASE_DIR / "data" / "chroma_db"
    demo_dir: Path = BASE_DIR / "data" / "demo"

    # LLM Provider Configuration
    default_llm_provider: str = os.getenv("DEFAULT_LLM_PROVIDER", "groq").lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    groq_model: str = os.getenv("GROQ_MODEL ","openai/gpt-oss-120b")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")

    # Embeddings & RAG
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size_tokens: int = 800
    chunk_overlap_tokens: int = 100
    retrieval_top_k: int = 6

    # Academic APIs & Rate Limiting
    contact_email: str = os.getenv("CONTACT_EMAIL", "paperpilot@example.com")
    semantic_scholar_api_key: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    arxiv_delay_seconds: float = 3.0  # Respect arXiv's 1 req / 3 sec guideline
    request_timeout_seconds: int = 20

    # Supported Providers
    supported_providers: tuple[str, ...] = field(
        default=("groq", "gemini", "ollama")
    )

    def ensure_directories(self) -> None:
        """Create required local storage directories if they don't exist."""
        for path in (
            self.data_dir,
            self.pdf_dir,
            self.cache_dir,
            self.chroma_dir,
            self.demo_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return initialized Settings and guarantee data folders exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
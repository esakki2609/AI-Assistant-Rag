"""Application settings: the ONE place where configuration is read.

Why pydantic-settings?
- Reads values from environment variables / a .env file (12-factor app style:
  the same Docker image runs locally, in staging and in prod; only env vars change).
- Validates types at startup: a typo like CHUNK_SIZE=abc crashes immediately with a
  clear error instead of failing deep inside a request later ("fail fast").
- SecretStr hides API keys when settings are printed or logged.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Paths are based on THIS file's location, not on the folder the app is started from,
# so the backend finds its files no matter where you run it. (In Docker, the env vars
# DOCUMENTS_DIR / CHROMA_* override these defaults.)
BACKEND_DIR = Path(__file__).resolve().parents[2]  # .../backend
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated env vars instead of crashing
    )

    # --- App -------------------------------------------------------------
    app_name: str = "Chat With Your Docs"
    environment: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    # json = one JSON object per line (production log systems); text = readable (local dev)
    log_format: Literal["json", "text"] = "json"

    # --- LLM (generation) --------------------------------------------------
    # Literal = only these exact values are allowed; anything else fails at startup.
    llm_provider: Literal["gemini", "groq"] = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_model: str = "llama-3.3-70b-versatile"  # used when provider is groq
    # Groq only: Gemini 3 models use fixed sampling and ignore temperature.
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)  # low = factual, less creative
    # Gemini only: how much the model "thinks" before answering. RAG answers come
    # from the given context, so little reasoning is needed: low = faster + fewer tokens.
    llm_thinking_level: Literal["low", "medium", "high"] = "low"
    llm_timeout_seconds: int = Field(default=60, gt=0)
    # Output guardrail: caps answer length (and cost). Policy answers are short.
    llm_max_output_tokens: int = Field(default=1024, gt=0)

    # --- Embeddings -------------------------------------------------------
    # Only "gemini" is implemented today; the switch exists so another provider
    # (e.g. a local model) can be added later without touching the pipeline code.
    embedding_provider: Literal["gemini"] = "gemini"
    embedding_model: str = "gemini-embedding-2"
    embedding_batch_size: int = Field(default=50, gt=0)  # texts per API call

    # --- Secrets (never hard-code; never commit) ----------------------------
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    # --- Vector store -------------------------------------------------------
    # local = embedded Chroma storing files in chroma_path (no server needed)
    # http  = connect to a Chroma server (used in Docker)
    chroma_mode: Literal["local", "http"] = "local"
    chroma_path: Path = REPO_ROOT / "chroma-data"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "documents"

    # --- RAG tuning (explained in Phase 2/3) -----------------------------------
    documents_dir: Path = REPO_ROOT / "data" / "documents"
    chunk_size: int = Field(default=800, gt=0)  # characters (~150-200 words)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=5, gt=0, le=20)
    # Chunks scoring below this are dropped; if none remain we answer "not found"
    # WITHOUT calling the LLM. Measured on our data: real policy questions scored
    # 0.68-0.81, clearly unrelated ones 0.50-0.55. (-1 disables the filter; used in tests.)
    min_relevance_score: float = Field(default=0.60, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def check_chunk_settings(self) -> "Settings":
        # Overlap >= size would make the splitter loop or produce useless chunks.
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache  # build Settings once and reuse it (it's read on every request otherwise)
def get_settings() -> Settings:
    return Settings()

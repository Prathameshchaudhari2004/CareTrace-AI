"""Application configuration using environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> repo root is 3 levels up
REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CareTrace AI"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    database_url: str = f"sqlite:///{(REPO_ROOT / 'data' / 'caretrace.db').as_posix()}"
    data_dir: str = str(REPO_ROOT / "data")
    upload_dir: str = str(REPO_ROOT / "data" / "uploads")
    index_dir: str = str(REPO_ROOT / "data" / "processed")
    experiments_dir: str = str(REPO_ROOT / "experiments")
    reports_dir: str = str(REPO_ROOT / "reports")

    max_upload_size_mb: int = 25
    ocr_text_char_threshold: int = 30
    tesseract_cmd: str = ""

    default_top_k: int = 10
    default_bm25_k1: float = 1.5
    default_bm25_b: float = 0.75

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    llm_provider: str = "extractive"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    allow_external_llm_for_uploaded_docs: bool = False

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for p in (
            self.data_dir,
            self.upload_dir,
            self.index_dir,
            self.experiments_dir,
            self.reports_dir,
        ):
            Path(p).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

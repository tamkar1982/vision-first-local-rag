"""Typed settings loaded from .env (keeps API secrets out of source code)."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    omlx_base_url: str = Field(default="http://localhost:8000/v1")
    omlx_api_key: str = Field(default="")
    omlx_model: str = Field(default="Qwen4-35B-A3B-oQ4e-mtp")

    # Dual-resolution PDF page rendering (sweet spot: 1280px std / 2048px hires)
    vision_std_dpi: int = Field(default=130, ge=72, le=400)
    vision_std_max_dim: int = Field(default=1280, ge=512, le=4096)
    vision_hires_dpi: int = Field(default=220, ge=150, le=600)
    vision_hires_max_dim: int = Field(default=2048, ge=1024, le=4096)
    vision_image_format: str = Field(default="jpeg")  # jpeg or png
    vision_jpeg_quality: int = Field(default=90, ge=60, le=100)

    # Hierarchical Qdrant Retrieval & Context Preservation
    default_top_k: int = Field(default=4, ge=1, le=50)
    default_window_radius: int = Field(default=1, ge=0, le=5)
    max_vision_pages: int = Field(default=6, ge=1, le=60)
    enable_cross_ref_expansion: bool = Field(default=True)
    block_size_pages: int = Field(default=4, ge=2, le=25)
    qdrant_url: str = Field(default="")  # Empty -> local embedded Qdrant on disk
    qdrant_collection: str = Field(default="vision_rag_hierarchy")
    embedding_model: str = Field(default="jinaai/jina-embeddings-v2-base-de")

    # Calibrated from live Qwen4-35B-A3B measurements on OMLX v0.8.5 (at 1280px / 2048px)
    est_tokens_per_std_page: int = Field(default=1450)
    est_tokens_per_hires_page: int = Field(default=2450)
    reserved_output_tokens: int = Field(default=4096)

    # Local storage
    data_dir: Path = Field(default=Path("data"))

    @property
    def resolved_data_dir(self) -> Path:
        p = self.data_dir
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        return self.resolved_data_dir / "vision_rag.db"

    @property
    def qdrant_path(self) -> Path:
        p = self.resolved_data_dir / "qdrant_storage"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def pages_dir(self) -> Path:
        p = self.resolved_data_dir / "pages"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def sample_pdfs_dir(self) -> Path:
        p = self.resolved_data_dir / "sample_pdfs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def benchmark_dir(self) -> Path:
        p = self.resolved_data_dir / "benchmark_results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def masked_api_key(self) -> str:
        if len(self.omlx_api_key) <= 10:
            return "***"
        return f"{self.omlx_api_key[:7]}...{self.omlx_api_key[-4:]}"


settings = Settings()

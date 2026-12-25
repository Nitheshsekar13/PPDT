from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    multimodal_provider: str = field(
        default_factory=lambda: os.getenv("MULTIMODAL_PROVIDER", "gemini").strip().lower() or "gemini"
    )
    stt_provider: str = field(
        default_factory=lambda: os.getenv("STT_PROVIDER", "gemini").strip().lower() or "gemini"
    )

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )

    max_image_size_mb: int = field(default_factory=lambda: _env_int("MAX_IMAGE_SIZE_MB", 10))
    max_sheet_size_mb: int = field(default_factory=lambda: _env_int("MAX_SHEET_SIZE_MB", 15))
    max_pdf_pages: int = field(default_factory=lambda: _env_int("MAX_PDF_PAGES", 5))
    max_video_size_mb: int = field(default_factory=lambda: _env_int("MAX_VIDEO_SIZE_MB", 100))
    max_video_duration_seconds: int = field(
        default_factory=lambda: _env_int("MAX_VIDEO_DURATION_SECONDS", 180)
    )
    max_sampled_frames: int = field(default_factory=lambda: _env_int("MAX_SAMPLED_FRAMES", 5))

    cors_origin: str = field(
        default_factory=lambda: os.getenv("CORS_ORIGIN", "http://localhost:5173").strip()
    )

    def missing_config_message(self) -> str | None:
        if not self.gemini_api_key:
            return "Analysis requires GEMINI_API_KEY to be configured in environment variables / .env or Streamlit Cloud Secrets."
        return None

    @property
    def configured(self) -> bool:
        return self.missing_config_message() is None

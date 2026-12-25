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
        default_factory=lambda: os.getenv("MULTIMODAL_PROVIDER", "gemini").strip().lower()
    )
    stt_provider: str = field(
        default_factory=lambda: os.getenv("STT_PROVIDER", "openai").strip().lower()
    )

    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_multimodal_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MULTIMODAL_MODEL", "gpt-4o-mini").strip()
    )
    openai_stt_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_STT_MODEL", "whisper-1").strip()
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
        missing: list[str] = []
        if self.multimodal_provider == "gemini" and not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        elif self.multimodal_provider == "openai" and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        elif self.multimodal_provider not in {"gemini", "openai"}:
            missing.append(f"MULTIMODAL_PROVIDER ('gemini' or 'openai', got '{self.multimodal_provider}')")

        if self.stt_provider == "openai" and not self.openai_api_key:
            if "OPENAI_API_KEY" not in missing:
                missing.append("OPENAI_API_KEY")
        elif self.stt_provider == "gemini" and not self.gemini_api_key:
            if "GEMINI_API_KEY" not in missing:
                missing.append("GEMINI_API_KEY")
        elif self.stt_provider not in {"openai", "gemini"}:
            missing.append(f"STT_PROVIDER ('openai' or 'gemini', got '{self.stt_provider}')")

        if not missing:
            return None
        return "Analysis requires API configuration in backend environment variables: " + ", ".join(missing) + "."

    @property
    def configured(self) -> bool:
        return self.missing_config_message() is None

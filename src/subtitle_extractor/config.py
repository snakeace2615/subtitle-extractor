from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SUBTITLE_EXTRACTOR_",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8011
    backend: str = "granite"
    model: str = "/home/simon/models/granite-speech-5.0-2b"
    aligner_model: str = "/home/simon/models/Qwen3-ForcedAligner-0.6B"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    attention: str = "sdpa"
    language: str = "english"
    task: str = "transcribe"

    input_dir: Path = Path("/home/simon/modeling-video")
    input_mount_source: str | None = r"Y:\模型制作视频"
    input_mount_type: str = "drvfs"
    input_mount_options: str = "ro"
    data_dir: Path = Path("/home/simon/subtitle-output")
    log_dir: Path = Path("logs")
    media_extensions: str = ".mp4,.mkv,.mov,.webm,.m4v,.avi"
    file_settle_seconds: int = Field(default=60, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    stale_lock_seconds: int = Field(default=3600, ge=1)
    profile_version: int = Field(default=1, ge=1)

    ffmpeg_path: str = "ffmpeg"
    ffmpeg_chunk_seconds: int = Field(default=60, ge=45, le=75)

    subtitle_max_seconds: float = Field(default=6.0, ge=1, le=15)
    subtitle_max_chars: int = Field(default=84, ge=20, le=200)
    subtitle_pause_seconds: float = Field(default=0.6, gt=0, le=3)
    subtitle_missing_end_seconds: float = Field(default=0.6, gt=0, le=2)
    subtitle_max_word_seconds: float = Field(default=3.0, gt=0, le=10)
    speech_precheck: bool = True
    speech_detector: Literal["silero", "energy"] = "silero"
    vad_threshold: float = Field(default=0.5, gt=0, lt=1)
    vad_padding_ms: int = Field(default=200, ge=0, le=1000)
    retry_window_seconds: float = Field(default=30, ge=5, le=120)
    retry_overlap_seconds: float = Field(default=1, ge=0, le=2)
    retry_levels: int = Field(default=2, ge=0, le=3)
    silence_floor_db: float = Field(default=-55.0, ge=-90, le=-20)

    @property
    def allowed_extensions(self) -> frozenset[str]:
        return frozenset(
            extension if extension.startswith(".") else f".{extension}"
            for item in self.media_extensions.split(",")
            if (extension := item.strip().lower())
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()

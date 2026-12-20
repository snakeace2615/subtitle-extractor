from pathlib import Path

from subtitle_extractor.asr.base import AsrBackend
from subtitle_extractor.asr.granite import GraniteAsrBackend
from subtitle_extractor.asr.mock import MockAsrBackend
from subtitle_extractor.asr.qwen3 import Qwen3AsrBackend
from subtitle_extractor.asr.segmentation import SegmentationOptions
from subtitle_extractor.config import Settings


def create_backend(settings: Settings) -> AsrBackend:
    if settings.backend == "mock":
        return MockAsrBackend()
    if settings.backend in {"granite", "qwen3"}:
        backend = GraniteAsrBackend if settings.backend == "granite" else Qwen3AsrBackend
        return backend(
            aligner_path=Path(settings.aligner_model),
            model_path=Path(settings.model),
            device=settings.device,
            dtype=settings.dtype,
            attention=settings.attention,
            task=settings.task,
            ffmpeg_path=settings.ffmpeg_path,
            chunk_seconds=settings.ffmpeg_chunk_seconds,
            temp_root=settings.data_dir.expanduser() / "temp",
            segmentation=SegmentationOptions(
                max_seconds=settings.subtitle_max_seconds,
                max_chars=settings.subtitle_max_chars,
                pause_seconds=settings.subtitle_pause_seconds,
                missing_end_seconds=settings.subtitle_missing_end_seconds,
                max_word_seconds=settings.subtitle_max_word_seconds,
            ),
            silence_floor_db=settings.silence_floor_db,
            speech_precheck=settings.speech_precheck,
            speech_detector=settings.speech_detector,
            vad_threshold=settings.vad_threshold,
            vad_padding_ms=settings.vad_padding_ms,
            retry_window_seconds=settings.retry_window_seconds,
            retry_overlap_seconds=settings.retry_overlap_seconds,
            retry_levels=settings.retry_levels,
        )
    raise RuntimeError(f"Unsupported ASR backend: {settings.backend}")

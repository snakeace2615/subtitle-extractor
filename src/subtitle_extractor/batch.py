from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from subtitle_extractor.asr import AsrBackend, create_backend
from subtitle_extractor.asr.quality import QualityIssue, QualityReport, RecognitionError
from subtitle_extractor.asr.segmentation import SEGMENTATION_VERSION
from subtitle_extractor.config import Settings
from subtitle_extractor.media import find_sidecar_audio
from subtitle_extractor.models import NoSpeechResult, SpeechStats, SubtitleDocument

LOGGER = logging.getLogger(__name__)
STATE_VERSION = 1


class FileFingerprint(BaseModel):
    relative_path: str
    size: int = Field(ge=0)
    mtime_ns: int = Field(ge=0)


class SourceFingerprint(FileFingerprint):
    sidecar_audio: FileFingerprint | None = None


class ProfileReference(BaseModel):
    fingerprint: str
    version: int = Field(ge=1)
    model: str
    dtype: str
    language: str


class StateError(BaseModel):
    type: str
    message: str


class ExtractionState(BaseModel):
    version: int = STATE_VERSION
    job_id: str
    source: SourceFingerprint
    profile: ProfileReference
    status: Literal["pending", "processing", "complete", "no_speech", "failed"]
    attempt: int = Field(ge=1)
    output: str | None = "source.subtitle.json"
    duration_seconds: float | None = None
    speech_seconds: float | None = None
    speech_ratio: float | None = None
    speech_regions: int | None = None
    rechecked: bool | None = None
    started_at: str
    completed_at: str | None = None
    error: StateError | None = None


@dataclass
class BatchSummary:
    discovered: int = 0
    completed: int = 0
    no_speech: int = 0
    skipped: int = 0
    failed: int = 0
    busy: int = 0
    deferred: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class TaskLock:
    def __init__(self, path: Path, stale_seconds: int) -> None:
        self.path = path
        self.stale_seconds = stale_seconds
        self.token = uuid.uuid4().hex
        self.acquired = False

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                descriptor = os.open(
                    self.path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o644,
                )
            except FileExistsError:
                if not self._is_stale():
                    return False
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue

            payload = {
                "token": self.token,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_at": utc_now(),
                "heartbeat_at": utc_now(),
            }
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            self.acquired = True
            return True

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("token") == self.token:
                self.path.unlink(missing_ok=True)
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("Could not safely remove task lock: %s", self.path)
        finally:
            self.acquired = False

    def _is_stale(self) -> bool:
        try:
            age_seconds = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return True
        if age_seconds <= self.stale_seconds:
            return False

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return True

        if payload.get("host") != socket.gethostname():
            return True
        pid = payload.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False


class BatchExtractor:
    def __init__(
        self,
        settings: Settings,
        backend_factory: Callable[[], AsrBackend] | None = None,
    ) -> None:
        self.settings = settings
        self.input_root = settings.input_dir.expanduser().resolve()
        self.data_root = settings.data_dir.expanduser().resolve()
        self.log_root = settings.log_dir.expanduser().resolve()
        self.video_log_path = self.log_root / "video-results.jsonl"
        self.backend_factory = backend_factory or (lambda: create_backend(settings))
        self._backend: AsrBackend | None = None
        self.profile = build_profile(settings)

    def run(self, statuses: set[str] | None = None) -> BatchSummary:
        if not self.input_root.is_dir():
            raise FileNotFoundError(f"Input directory not found: {self.input_root}")
        self._prepare_data_directories()

        media_paths = list(iter_media_files(self.input_root, self.settings.allowed_extensions))
        if statuses is not None:
            if not statuses or not statuses <= {
                "pending",
                "failed",
                "processing",
                "complete",
                "no_speech",
            }:
                raise ValueError("Unsupported extraction status filter")
            selected = []
            for media_path in media_paths:
                job_id = job_id_for(media_path.relative_to(self.input_root).as_posix())
                state = read_state(
                    self.data_root / "jobs" / job_id[:2] / job_id / "extract.state.json"
                )
                # Explicit status filters select existing states only, never unseen media.
                if state is not None and state.status in statuses:
                    selected.append(media_path)
            media_paths = selected
        summary = BatchSummary(discovered=len(media_paths))
        for media_path in media_paths:
            outcome = self._process_media(media_path)
            setattr(summary, outcome, getattr(summary, outcome) + 1)
        return summary

    def _selected_path(self, relative_path: str) -> Path:
        selector = PurePosixPath(relative_path)
        if (
            not relative_path
            or selector.is_absolute()
            or ".." in selector.parts
            or "\\" in relative_path
            or ":" in relative_path
        ):
            raise ValueError("Expected a safe media-relative path")
        media_path = self.input_root.joinpath(*selector.parts)
        if not media_path.resolve().is_relative_to(self.input_root):
            raise ValueError("Media path is outside the configured input directory")
        if (
            not media_path.is_file()
            or media_path.suffix.lower() not in self.settings.allowed_extensions
        ):
            raise ValueError("Selected media file is missing or has an unsupported extension")
        return media_path

    def detect_speech(self, relative_path: str) -> SpeechStats:
        path = self._selected_path(relative_path)
        backend = self.backend
        if not hasattr(backend, "detect_speech"):
            raise RuntimeError("Selected ASR backend does not support speech detection")
        return backend.detect_speech(path)

    def run_one(self, relative_path: str) -> BatchSummary:
        media_path = self._selected_path(relative_path)
        self._prepare_data_directories()
        summary = BatchSummary(discovered=1)
        outcome = self._process_media(media_path)
        setattr(summary, outcome, 1)
        return summary

    @property
    def backend(self) -> AsrBackend:
        if self._backend is None:
            self._backend = self.backend_factory()
        return self._backend

    def _prepare_data_directories(self) -> None:
        for name in ("jobs", "locks", "temp", "failed"):
            (self.data_root / name).mkdir(parents=True, exist_ok=True)
        self.log_root.mkdir(parents=True, exist_ok=True)

    def _process_media(
        self,
        media_path: Path,
    ) -> Literal["completed", "no_speech", "skipped", "failed", "busy", "deferred"]:
        relative_path = media_path.relative_to(self.input_root).as_posix()
        job_id = job_id_for(relative_path)
        job_dir = self.data_root / "jobs" / job_id[:2] / job_id
        state_path = job_dir / "extract.state.json"
        output_path = job_dir / "source.subtitle.json"

        try:
            source = fingerprint_source(media_path, self.input_root)
        except OSError as exc:
            LOGGER.error("Cannot inspect %s: %s", media_path, exc)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            return "failed"

        if not source_is_settled(source, self.settings.file_settle_seconds):
            LOGGER.info("Deferred unsettled media: %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="deferred",
            )
            return "deferred"

        previous_state = read_state(state_path)

        if self._can_skip(previous_state, source, output_path):
            LOGGER.info("Skipped completed media: %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="skipped",
            )
            return "skipped"

        same_attempt_series = bool(
            previous_state
            and previous_state.source == source
            and previous_state.profile.fingerprint == self.profile.fingerprint
        )
        quality_limit_reached = bool(
            same_attempt_series
            and previous_state
            and previous_state.status == "failed"
            and previous_state.attempt >= self.settings.max_attempts
            and previous_state.error
            and previous_state.error.type in {"RecognitionError", "WordTimestampError"}
        )
        if (
            same_attempt_series
            and previous_state is not None
            and previous_state.status == "failed"
            and previous_state.attempt >= self.settings.max_attempts
            and not quality_limit_reached
        ):
            LOGGER.error("Maximum attempts reached for: %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="failed",
                attempt=previous_state.attempt,
                error="Maximum attempts reached",
            )
            return "failed"
        attempt = previous_state.attempt + 1 if same_attempt_series and previous_state else 1

        lock = TaskLock(
            self.data_root / "locks" / f"{job_id}.extract.lock",
            self.settings.stale_lock_seconds,
        )
        if not lock.acquire():
            LOGGER.info("Task is already locked: %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="busy",
                attempt=attempt,
            )
            return "busy"

        started_at = utc_now()
        processing_state = ExtractionState(
            job_id=job_id,
            source=source,
            profile=self.profile,
            status="processing",
            attempt=attempt,
            started_at=started_at,
        )
        try:
            current_source = fingerprint_source(media_path, self.input_root)
            if current_source != source:
                LOGGER.info(
                    "Deferred media that changed before processing: %s", source.relative_path
                )
                self._record_video_result(
                    media_path=media_path,
                    relative_path=relative_path,
                    job_id=job_id,
                    job_dir=job_dir,
                    output_path=output_path,
                    status="deferred",
                    attempt=attempt,
                )
                return "deferred"

            job_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_model(state_path, processing_state)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="processing",
                attempt=attempt,
                event="started",
            )
            backend = self.backend
            if hasattr(backend, "transcribe_job"):
                context = {
                    "job_dir": job_dir,
                    "source_fingerprint": hashlib.sha256(
                        canonical_json(source.model_dump()).encode()
                    ).hexdigest(),
                    "profile_fingerprint": self.profile.fingerprint,
                }
                if quality_limit_reached and hasattr(backend, "transcribe_job_best_effort"):
                    document = backend.transcribe_job_best_effort(
                        media_path, self.settings.language, **context
                    )
                else:
                    try:
                        document = backend.transcribe_job(
                            media_path, self.settings.language, **context
                        )
                    except RecognitionError:
                        if attempt < self.settings.max_attempts or not hasattr(
                            backend, "transcribe_job_best_effort"
                        ):
                            raise
                        document = backend.transcribe_job_best_effort(
                            media_path, self.settings.language, **context
                        )
            else:
                document = backend.transcribe(media_path, self.settings.language)
            if fingerprint_source(media_path, self.input_root) != source:
                raise RuntimeError("Source media changed during transcription")

            if isinstance(document, NoSpeechResult):
                state = processing_state.model_copy(
                    update={**document.model_dump(), "completed_at": utc_now(), "output": None}
                )
                atomic_write_model(state_path, state)
                LOGGER.info("No speech detected after two passes: %s", relative_path)
                self._record_video_result(
                    media_path=media_path,
                    relative_path=relative_path,
                    job_id=job_id,
                    job_dir=job_dir,
                    output_path=output_path,
                    status="no_speech",
                    attempt=attempt,
                )
                return "no_speech"

            document = SubtitleDocument.model_validate(
                document.model_copy(update={"media_file": source.relative_path})
            )
            atomic_write_model(output_path, document)
            validated_document = SubtitleDocument.model_validate_json(
                output_path.read_text(encoding="utf-8")
            )
            if validated_document.media_file != source.relative_path:
                raise RuntimeError("Published subtitle contains the wrong media path")

            complete_state = processing_state.model_copy(
                update={"status": "complete", "completed_at": utc_now()}
            )
            quality_path = job_dir / "extract.quality.json"
            if hasattr(backend, "transcribe_job") and quality_path.exists():
                report = QualityReport.model_validate_json(quality_path.read_text())
                if report.profile_fingerprint != self.profile.fingerprint:
                    raise RuntimeError("Quality report profile does not match current extraction")
                if report.speech is not None:
                    complete_state = complete_state.model_copy(update=report.speech.model_dump())
                if report.needs_review:
                    LOGGER.warning("Completed with recognition warnings; review %s", quality_path)
                report.status = "complete"
                report.published_source_sha256 = hashlib.sha256(
                    output_path.read_bytes()
                ).hexdigest()
                atomic_write_model(quality_path, report)
            atomic_write_model(state_path, complete_state)
            LOGGER.info("Completed media: %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="completed",
                attempt=attempt,
            )
            return "completed"
        except Exception as exc:
            LOGGER.exception("Extraction failed for %s", source.relative_path)
            quality_path = job_dir / "extract.quality.json"
            if quality_path.exists():
                try:
                    report = QualityReport.model_validate_json(quality_path.read_text())
                    report.status = "failed"
                    report.published_source_sha256 = None
                    report.issues.append(
                        QualityIssue(
                            code="job_failed",
                            start=0,
                            end=0,
                            message=str(exc)[:500],
                            severity="error",
                        )
                    )
                    atomic_write_model(quality_path, report)
                except (OSError, ValueError):
                    LOGGER.exception("Could not update quality report for %s", source.relative_path)
            failed_state = processing_state.model_copy(
                update={
                    "status": "failed",
                    "completed_at": utc_now(),
                    "error": StateError(
                        type=type(exc).__name__,
                        message=str(exc).strip()[:500] or "Unknown extraction error",
                    ),
                }
            )
            try:
                job_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_model(state_path, failed_state)
            except OSError:
                LOGGER.exception("Could not persist failed state for %s", source.relative_path)
            self._record_video_result(
                media_path=media_path,
                relative_path=relative_path,
                job_id=job_id,
                job_dir=job_dir,
                output_path=output_path,
                status="failed",
                attempt=attempt,
                error=f"{type(exc).__name__}: {str(exc).strip() or 'Unknown extraction error'}",
            )
            return "failed"
        finally:
            lock.release()

    def _record_video_result(
        self,
        *,
        media_path: Path,
        relative_path: str,
        job_id: str,
        job_dir: Path,
        output_path: Path,
        status: str,
        attempt: int | None = None,
        event: str = "result",
        error: str | None = None,
    ) -> None:
        payload: dict[str, object] = {
            "timestamp": utc_now(),
            "event": event,
            "status": status,
            "video": relative_path,
            "media_path": str(media_path),
            "job_id": job_id,
            "job_dir": str(job_dir),
            "output_path": None if status == "no_speech" else str(output_path),
        }
        if attempt is not None:
            payload["attempt"] = attempt
        if error is not None:
            payload["error"] = error[:500]

        try:
            self.log_root.mkdir(parents=True, exist_ok=True)
            with self.video_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            LOGGER.warning("Could not append video result log %s: %s", self.video_log_path, exc)

    def _can_skip(
        self,
        state: ExtractionState | None,
        source: SourceFingerprint,
        output_path: Path,
    ) -> bool:
        if (
            state is None
            or state.source != source
            or state.profile.fingerprint != self.profile.fingerprint
        ):
            return False
        if state.status == "no_speech":
            return (
                state.output is None
                and state.rechecked is True
                and state.speech_regions == state.speech_seconds == state.speech_ratio == 0
                and state.duration_seconds is not None
                and state.duration_seconds > 0
            )
        if state.status != "complete" or state.output != output_path.name:
            return False
        try:
            document = SubtitleDocument.model_validate_json(output_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            return False
        return document.media_file == source.relative_path


def iter_media_files(root: Path, extensions: frozenset[str]) -> Iterator[Path]:
    pending_directories = [root]
    found: list[Path] = []
    while pending_directories:
        directory = pending_directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending_directories.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    path = Path(entry.path)
                    if path.suffix.lower() in extensions:
                        found.append(path)
    yield from sorted(found, key=lambda path: path.relative_to(root).as_posix())


def fingerprint_source(path: Path, root: Path) -> SourceFingerprint:
    relative_path = path.relative_to(root).as_posix()
    stat = os.stat(path, follow_symlinks=False)
    sidecar_path = find_sidecar_audio(path)
    sidecar_audio = fingerprint_file(sidecar_path, root) if sidecar_path is not None else None
    return SourceFingerprint(
        relative_path=relative_path,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sidecar_audio=sidecar_audio,
    )


def fingerprint_file(path: Path, root: Path) -> FileFingerprint:
    stat = os.stat(path, follow_symlinks=False)
    return FileFingerprint(
        relative_path=path.relative_to(root).as_posix(),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def source_is_settled(source: SourceFingerprint, settle_seconds: int) -> bool:
    newest_mtime_ns = max(
        source.mtime_ns,
        source.sidecar_audio.mtime_ns if source.sidecar_audio is not None else 0,
    )
    return time.time_ns() - newest_mtime_ns >= settle_seconds * 1_000_000_000


def job_id_for(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()


def build_profile(settings: Settings) -> ProfileReference:
    payload = {
        "profile_version": settings.profile_version,
        "model": model_identity(settings.model),
        "dtype": settings.dtype,
        "device": settings.device,
        "attention": settings.attention,
        "language": settings.language,
        "task": settings.task,
        "schema_version": "subtitle-document/v1",
        "audio_sample_rate": 16000,
        "ffmpeg_chunk_seconds": settings.ffmpeg_chunk_seconds,
        "segmentation_version": SEGMENTATION_VERSION,
        "word_timestamps": True,
        "subtitle_max_seconds": settings.subtitle_max_seconds,
        "subtitle_max_chars": settings.subtitle_max_chars,
        "subtitle_pause_seconds": settings.subtitle_pause_seconds,
        "subtitle_missing_end_seconds": settings.subtitle_missing_end_seconds,
        "subtitle_max_word_seconds": settings.subtitle_max_word_seconds,
        "silence_floor_db": settings.silence_floor_db,
        "speech_detector": settings.speech_detector,
        "speech_precheck": "silero-v1"
        if settings.speech_precheck and settings.speech_detector == "silero"
        else None,
        "vad_version": package_version("silero-vad")
        if settings.speech_detector == "silero"
        else None,
        "vad_threshold": settings.vad_threshold,
        "vad_padding_ms": settings.vad_padding_ms,
        "retry_window_seconds": settings.retry_window_seconds,
        "retry_overlap_seconds": settings.retry_overlap_seconds,
        "retry_levels": settings.retry_levels,
        "transformers_version": package_version("transformers"),
    }
    payload.update(
        backend=settings.backend,
        chunking="speech-gaps-45-75-v1",
        aligner=model_identity(settings.aligner_model),
        qwen_asr_version=package_version("qwen-asr"),
    )
    if settings.backend == "granite":
        # Preserve the fingerprint of previous single-pass (empty keyword list) runs.
        payload.update(granite_prompt_version=2, keywords=[])
    fingerprint = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return ProfileReference(
        fingerprint=f"sha256:{fingerprint}",
        version=settings.profile_version,
        model=Path(settings.model).name,
        dtype=settings.dtype,
        language=settings.language,
    )


def model_identity(model: str) -> dict[str, object]:
    model_path = Path(model).expanduser()
    if not model_path.is_dir():
        return {"identifier": model}

    selected_files: set[Path] = set(model_path.glob("*.safetensors"))
    for name in (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    ):
        candidate = model_path / name
        if candidate.is_file():
            selected_files.add(candidate)
    files = []
    for path in sorted(selected_files):
        stat = path.stat()
        files.append(
            {
                "path": path.relative_to(model_path).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {"path": str(model_path.resolve()), "files": files}


def canonical_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_state(path: Path) -> ExtractionState | None:
    try:
        return ExtractionState.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def atomic_write_model(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        content = model.model_dump_json(indent=2) + "\n"
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"

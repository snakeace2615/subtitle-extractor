from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

from subtitle_extractor.asr.activity import activity_regions
from subtitle_extractor.asr.chunking import RATE, speech_chunks
from subtitle_extractor.asr.quality import (
    QualityIssue,
    QualityReport,
    RecognitionError,
    WordTimestampError,
    atomic_write,
)
from subtitle_extractor.asr.recovery import ChunkRecovery, crop_wav
from subtitle_extractor.asr.segmentation import (
    SegmentationOptions,
    reject_repeated_segments,
    segments_from_words,
)
from subtitle_extractor.asr.timestamps import (
    bounds,
    normalized_text,
    repair_word_timestamps,
    retry_groups,
    segments_from_sentences,
    transcript,
)
from subtitle_extractor.asr.vad import SileroDetector, digitally_silent
from subtitle_extractor.media import find_sidecar_audio
from subtitle_extractor.models import NoSpeechResult, SpeechStats, SubtitleDocument, SubtitleSegment

LOGGER = logging.getLogger(__name__)


class ChunkedAsrBackend:
    name: str

    def __init__(
        self,
        *,
        model_path: Path,
        device: str,
        dtype: str,
        attention: str,
        task: str,
        ffmpeg_path: str,
        chunk_seconds: int,
        temp_root: Path,
        segmentation: SegmentationOptions | None = None,
        silence_floor_db: float = -55.0,
        speech_precheck: bool = True,
        speech_detector: str = "silero",
        vad_threshold: float = 0.5,
        vad_padding_ms: int = 200,
        retry_window_seconds: float = 30,
        retry_overlap_seconds: float = 1,
        retry_levels: int = 2,
    ) -> None:
        self.model_path = model_path.expanduser().resolve()
        self.model_name = self.model_path.name
        self.device = device
        self.dtype_name = dtype
        self.attention = attention
        self.task = task
        self.ffmpeg_path = ffmpeg_path
        self.chunk_seconds = chunk_seconds
        self.temp_root = temp_root
        self.segmentation = segmentation or SegmentationOptions()
        self.silence_floor_db = silence_floor_db
        self.speech_precheck = speech_precheck
        self.speech_detector = speech_detector
        self._vad = (
            SileroDetector(vad_threshold, vad_padding_ms, recheck_empty=speech_precheck)
            if speech_detector == "silero"
            else None
        )
        self.retry_window_seconds = retry_window_seconds
        self.retry_overlap_seconds = retry_overlap_seconds
        self.retry_levels = retry_levels
        self._pipeline: Any | None = None

    def _infer(self, path: Path, language: str, *, sentences: bool = False) -> dict[str, Any]:
        raise NotImplementedError

    def transcribe(self, media_path: Path, language: str) -> SubtitleDocument | NoSpeechResult:
        return self._transcribe(media_path, language)

    def transcribe_job(
        self,
        media_path: Path,
        language: str,
        *,
        job_dir: Path,
        source_fingerprint: str,
        profile_fingerprint: str,
    ) -> SubtitleDocument | NoSpeechResult:
        return self._transcribe(
            media_path,
            language,
            job_dir=job_dir,
            source_fingerprint=source_fingerprint,
            profile_fingerprint=profile_fingerprint,
        )

    def transcribe_job_best_effort(
        self,
        media_path: Path,
        language: str,
        *,
        job_dir: Path,
        source_fingerprint: str,
        profile_fingerprint: str,
    ) -> SubtitleDocument | NoSpeechResult:
        return self._transcribe(
            media_path,
            language,
            job_dir=job_dir,
            source_fingerprint=source_fingerprint,
            profile_fingerprint=profile_fingerprint,
            best_effort=True,
        )

    def _transcribe(
        self,
        media_path: Path,
        language: str,
        *,
        job_dir: Path | None = None,
        source_fingerprint: str = "api",
        profile_fingerprint: str = "api",
        best_effort: bool = False,
    ) -> SubtitleDocument | NoSpeechResult:
        if shutil.which(self.ffmpeg_path) is None:
            raise RuntimeError(f"FFmpeg executable not found: {self.ffmpeg_path}")
        self.temp_root.mkdir(parents=True, exist_ok=True)
        report = QualityReport(
            source_fingerprint=source_fingerprint,
            profile_fingerprint=profile_fingerprint,
            needs_review=best_effort,
        )
        report_path = job_dir / "extract.quality.json" if job_dir is not None else None

        def save_report() -> None:
            if report_path is not None:
                atomic_write(report_path, report)

        if best_effort:
            LOGGER.warning(
                "Quality retry limit reached; continuing with review warnings: %s", media_path
            )
            report.issues.append(
                QualityIssue(
                    code="best_effort_mode",
                    start=0,
                    end=0,
                    message="Strict attempts exhausted; suspect text may be retained and unusable windows omitted.",
                )
            )
        recovery = ChunkRecovery(
            lambda path, offset, core, issues: self._recognize(
                path, language, offset, core, issues
            ),
            report,
            cache_dir=(
                job_dir / ("extract.chunks.best-effort" if best_effort else "extract.chunks")
            )
            if job_dir is not None
            else None,
            window_seconds=self.retry_window_seconds,
            overlap_seconds=self.retry_overlap_seconds,
            retry_levels=self.retry_levels,
            fallback=(
                lambda path, offset, core, issues: self._recognize_best_effort(
                    path, language, offset, core, issues
                )
            )
            if best_effort
            else None,
        )
        segments: list[SubtitleSegment] = []
        offset = 0.0
        save_report()
        try:
            with tempfile.TemporaryDirectory(
                prefix=f"{self.name}-", dir=self.temp_root
            ) as temp_dir:
                frames = 0
                chunks = self._extract_audio_chunks(media_path, Path(temp_dir), report)
                if report.speech is not None:
                    if report.speech.speech_regions == 0:
                        report.status = "no_speech"
                        report.needs_review = False
                        save_report()
                        return NoSpeechResult(duration_seconds=report.speech.duration_seconds)
                    save_report()
                for chunk_path in chunks:
                    segments.extend(recovery.run(chunk_path, offset))
                    frames += round(self._wav_duration(chunk_path) * RATE)
                    offset = frames / RATE
                    report.completed_chunks += 1
                    save_report()
            segments = [segment.model_copy(update={"id": i}) for i, segment in enumerate(segments)]
            try:
                reject_repeated_segments(segments)
            except RecognitionError as exc:
                if not best_effort:
                    raise
                report.issues.append(
                    QualityIssue(
                        code="repetition_retained",
                        start=segments[0].start,
                        end=segments[-1].end,
                        message=str(exc),
                    )
                )
            if not segments:
                raise RecognitionError(
                    "No speech subtitles found; extraction will not publish an empty document"
                )
            document = SubtitleDocument(
                media_file=str(media_path),
                source_language="und" if language == "auto" else language,
                segments=segments,
            )
            report.status = "recognized" if job_dir is not None else "complete"
            save_report()
            return document
        except Exception as exc:
            report.status = "failed"
            report.issues.append(
                QualityIssue(
                    code="extraction_failed",
                    start=offset,
                    end=offset,
                    message=str(exc)[:500],
                    severity="error",
                )
            )
            save_report()
            raise

    def _recognize_best_effort(
        self,
        path: Path,
        language: str,
        offset: float,
        core: tuple[float, float],
        issues: list[QualityIssue],
    ) -> list[SubtitleSegment]:
        # Infer exactly the owned audio so context cannot leak into adjacent subtitles.
        with tempfile.TemporaryDirectory(prefix="best-effort-", dir=path.parent) as temporary:
            cropped = Path(temporary) / "sentence.wav"
            crop_wav(path, cropped, core[0], core[1])
            speech = self._vad(cropped) if self._vad is not None else None
            segments: list[SubtitleSegment] = []
            if speech is None or speech:
                result = self._infer(cropped, language, sentences=True)
                chunks = result.get("chunks")
                if not isinstance(chunks, list):
                    chunks = []
                previous_end = round(offset + core[0], 3)
                for chunk in chunks:
                    try:
                        if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                            raise RecognitionError("Malformed sentence")
                        start, end = bounds(chunk)
                        start = max(previous_end, round(offset + core[0] + start, 3))
                        end = round(offset + core[0] + min(end, core[1] - core[0]), 3)
                        if end <= start or not chunk["text"].strip():
                            raise RecognitionError("Unusable sentence bounds or text")
                    except RecognitionError as exc:
                        issues.append(
                            QualityIssue(
                                code="unusable_sentence_omitted",
                                start=offset + core[0],
                                end=offset + core[1],
                                message=str(exc),
                            )
                        )
                        continue
                    segments.append(
                        SubtitleSegment(
                            id=len(segments),
                            start=start,
                            end=end,
                            text=chunk["text"].strip(),
                        )
                    )
                    previous_end = end
            issues.append(
                QualityIssue(
                    code="best_effort_sentence" if segments else "unrecognized_window_omitted",
                    start=offset + core[0],
                    end=offset + core[1],
                    message=(
                        "Sentence inference accepted without matching the original transcript; review text and timing."
                        if segments
                        else "No usable speech subtitles; continued past this window."
                    ),
                )
            )
            return segments

    def _recognize(
        self,
        path: Path,
        language: str,
        offset: float,
        core: tuple[float, float],
        issues: list[QualityIssue],
        *,
        repair_timestamps: bool = True,
    ) -> list[SubtitleSegment]:
        duration = self._wav_duration(path)
        if digitally_silent(path):
            issues.append(
                QualityIssue(
                    code="digital_silence",
                    start=offset + core[0],
                    end=offset + core[1],
                    message="Skipped exact zero PCM",
                    severity="info",
                )
            )
            return []
        activity = activity_regions(path, self.silence_floor_db)
        speech = self._vad(path) if self._vad is not None else None
        result = self._infer(path, language)
        result = repair_word_timestamps(
            result, speech, self.segmentation.max_word_seconds, offset, issues
        )
        # Give overlapping retry windows disjoint word ownership, using each word's midpoint.
        if isinstance(result.get("chunks"), list):
            owned = []
            for word in result["chunks"]:
                stamp = word.get("timestamp") if isinstance(word, dict) else None
                if isinstance(stamp, (list, tuple)) and len(stamp) == 2:
                    start, end = stamp
                    if (
                        isinstance(start, (int, float))
                        and math.isfinite(start)
                        and (end is None or isinstance(end, (int, float)) and math.isfinite(end))
                    ):
                        if not (0 <= start < duration) or (end is not None and end < start):
                            owned.append(word)  # Preserve invalid data for the validator.
                            continue
                        midpoint = (start + (min(end, duration) if end is not None else start)) / 2
                        if not core[0] <= midpoint < core[1]:
                            continue
                        bounded_end = min(end, core[1]) if end is not None else None
                        word = {**word, "timestamp": (max(start, core[0]), bounded_end)}
                owned.append(word)
            # A valid neighboring context transcript can legitimately leave an empty core.
            if result["chunks"] and not owned:
                result = {**result, "text": ""}
            result = {**result, "chunks": owned}
        first_issue = len(issues)
        try:
            segments = segments_from_words(
                result, offset, min(duration, core[1]), 0, self.segmentation, activity, issues
            )
        except WordTimestampError:
            if not repair_timestamps:
                raise
            # Discard diagnostics from the aborted grouping pass, but retain VAD repairs.
            del issues[first_issue:]
            segments = self._recover_word_timestamps(path, language, offset, core, result, issues)
        if (
            speech is not None
            and not segments
            and any(a < core[1] and core[0] < b for a, b in speech)
        ):
            raise RecognitionError(
                f"Speech detected but no transcript near {offset + core[0]:.3f}s"
            )
        if speech is not None and segments:
            outside = [
                segment
                for segment in segments
                if not any(
                    offset + start < segment.end and segment.start < offset + end
                    for start, end in speech
                )
            ]
            if sum(len(s.text) for s in outside) > sum(len(s.text) for s in segments) / 2:
                raise RecognitionError(
                    f"Speech detector disagrees with recognition near {offset + core[0]:.3f}s"
                )
            for segment in outside:
                issues.append(
                    QualityIssue(
                        code="vad_text_conflict",
                        start=segment.start,
                        end=segment.end,
                        message="Text outside VAD speech retained for review",
                    )
                )
        return segments

    def _recover_word_timestamps(
        self,
        path: Path,
        language: str,
        offset: float,
        core: tuple[float, float],
        result: dict[str, Any],
        issues: list[QualityIssue],
    ) -> list[SubtitleSegment]:
        chunks = result["chunks"]
        groups = retry_groups(chunks, self.segmentation.max_word_seconds)
        duration = self._wav_duration(path)
        segments: list[SubtitleSegment] = []
        cursor = 0
        for first, last in groups:
            # Already reliable words are grouped directly, never sent to the model again.
            segments.extend(
                segments_from_words(
                    {"chunks": chunks[cursor:first]},
                    offset,
                    core[1],
                    0,
                    self.segmentation,
                    issues=issues,
                )
            )
            begin = max(core[0], bounds(chunks[first - 1])[1] if first else core[0])
            end = min(core[1], bounds(chunks[last])[0] if last < len(chunks) else core[1])
            if end - begin > min(30, self.retry_window_seconds):
                raise RecognitionError("Unreliable word region needs a smaller audio window")
            expected = transcript(chunks[first:last])
            recovered = None
            with tempfile.TemporaryDirectory(prefix="alignment-", dir=path.parent) as temporary:
                retry_path = Path(temporary) / "retry.wav"
                for attempt in range(self.retry_levels):
                    # Change context on each bounded attempt; ownership stays fixed.
                    padding = self.retry_overlap_seconds * (attempt + 1) / self.retry_levels
                    crop_start = max(0, begin - padding)
                    crop_end = min(duration, end + padding)
                    crop_wav(path, retry_path, crop_start, crop_end)
                    issues.append(
                        QualityIssue(
                            code="word_timestamp_retry",
                            start=offset + begin,
                            end=offset + end,
                            message=f"Local word alignment attempt {attempt + 1}; "
                            "unaffected words retained",
                        )
                    )
                    attempt_issues: list[QualityIssue] = []
                    try:
                        candidate = self._recognize(
                            retry_path,
                            language,
                            offset + crop_start,
                            (begin - crop_start, end - crop_start),
                            attempt_issues,
                            repair_timestamps=False,
                        )
                        if normalized_text(" ".join(s.text for s in candidate)) != normalized_text(
                            expected
                        ):
                            raise RecognitionError("Local alignment retry changed transcript")
                        ChunkRecovery._validate(candidate, offset, (begin, end))
                    except RecognitionError as exc:
                        issues.append(
                            QualityIssue(
                                code="word_timestamp_retry_failed",
                                start=offset + begin,
                                end=offset + end,
                                message=str(exc),
                            )
                        )
                    else:
                        recovered = candidate
                        issues.extend(attempt_issues)
                        break
                if recovered is None:
                    # Sentence inference uses exactly the owned region. Never split a
                    # sentence at a retry boundary using a guessed word position.
                    crop_wav(path, retry_path, begin, end)
                    sentence_result = self._infer(retry_path, language, sentences=True)
                    speech = self._vad(retry_path) if self._vad is not None else None
                    recovered = segments_from_sentences(
                        sentence_result, expected, offset + begin, end - begin, speech, issues
                    )
            segments.extend(recovered)
            cursor = last
        segments.extend(
            segments_from_words(
                {"chunks": chunks[cursor:]},
                offset,
                core[1],
                0,
                self.segmentation,
                issues=issues,
            )
        )
        segments = [segment.model_copy(update={"id": i}) for i, segment in enumerate(segments)]
        ChunkRecovery._validate(segments, offset, core)
        return segments

    def detect_speech(self, media_path: Path) -> SpeechStats:
        if self._vad is None:
            raise RuntimeError("Speech detection requires SPEECH_DETECTOR=silero")
        with tempfile.TemporaryDirectory(prefix="speech-") as directory:
            pcm = Path(directory) / "audio.pcm"
            self._decode_audio(media_path, pcm)
            return self._vad.inspect_pcm(pcm)

    def _extract_audio_chunks(
        self, media_path: Path, directory: Path, report: QualityReport
    ) -> Iterator[Path]:
        pcm = directory / "audio.pcm"
        self._decode_audio(media_path, pcm)
        if self.speech_precheck and self._vad is not None:
            report.speech = self._vad.inspect_pcm(pcm)
        detect = self._vad or partial(activity_regions, floor_db=self.silence_floor_db)
        return speech_chunks(pcm, self.chunk_seconds, detect)

    def _decode_audio(self, media_path: Path, output_path: Path) -> None:
        completed = self._run_audio_extraction(media_path, output_path)
        if completed.returncode != 0 and self._audio_stream_is_missing(completed.stderr):
            sidecar_path = find_sidecar_audio(media_path)
            if sidecar_path is None:
                raise RuntimeError(
                    "Video contains no audio stream and no same-name M4A sidecar was found: "
                    f"{media_path}"
                )
            LOGGER.info("Using sidecar audio for %s: %s", media_path, sidecar_path)
            completed = self._run_audio_extraction(sidecar_path, output_path)

        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1000:]
            raise RuntimeError(f"FFmpeg audio extraction failed: {detail}")

    def _run_audio_extraction(
        self,
        audio_source: Path,
        output_path: Path,
    ) -> subprocess.CompletedProcess[str]:
        command = [
            self.ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_source),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            str(output_path),
        ]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    @staticmethod
    def _audio_stream_is_missing(stderr: str) -> bool:
        detail = stderr.lower()
        return "matches no streams" in detail or "does not contain any stream" in detail

    @staticmethod
    def _wav_duration(path: Path) -> float:
        with wave.open(str(path), "rb") as audio:
            return audio.getnframes() / audio.getframerate()

    @staticmethod
    def _segments_from_result(
        result: dict[str, Any],
        offset: float,
        chunk_duration: float,
        first_id: int,
        options: SegmentationOptions | None = None,
        activity: list[tuple[float, float]] | None = None,
    ) -> list[SubtitleSegment]:
        return segments_from_words(result, offset, chunk_duration, first_id, options, activity)

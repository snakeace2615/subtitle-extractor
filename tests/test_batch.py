import json
import os
import socket
from pathlib import Path

from subtitle_extractor.batch import BatchExtractor, job_id_for
from subtitle_extractor.config import Settings
from subtitle_extractor.models import SubtitleDocument, SubtitleSegment


class RecordingBackend:
    name = "recording"
    model_name = "recording-asr"

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[Path] = []
        self.fail = fail

    def transcribe(self, media_path: Path, language: str) -> SubtitleDocument:
        self.calls.append(media_path)
        if self.fail:
            raise RuntimeError("synthetic ASR failure")
        return SubtitleDocument(
            media_file=str(media_path),
            source_language=language,
            segments=[SubtitleSegment(id=0, start=0, end=1.5, text="Hello")],
        )


class MutatingBackend(RecordingBackend):
    def transcribe(self, media_path: Path, language: str) -> SubtitleDocument:
        document = super().transcribe(media_path, language)
        media_path.write_bytes(media_path.read_bytes() + b" changed")
        return document


def make_settings(input_dir: Path, data_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "backend": "mock",
        "model": "mock-asr",
        "input_dir": input_dir,
        "data_dir": data_dir,
        "log_dir": data_dir.parent / "logs",
        "file_settle_seconds": 0,
        "language": "english",
    }
    values.update(overrides)
    return Settings(**values)


def output_path(data_dir: Path, relative_path: str) -> Path:
    job_id = job_id_for(relative_path)
    return data_dir / "jobs" / job_id[:2] / job_id / "source.subtitle.json"


def read_video_log(log_dir: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (log_dir / "video-results.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_recursive_scan_processes_nested_media_and_skips_hidden(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    nested_video = input_dir / "course" / "part 1" / "lesson.mp4"
    nested_video.parent.mkdir(parents=True)
    nested_video.write_bytes(b"video")
    second_video = input_dir / "overview.MKV"
    second_video.write_bytes(b"video")
    hidden_video = input_dir / ".cache" / "hidden.mp4"
    hidden_video.parent.mkdir()
    hidden_video.write_bytes(b"hidden")
    (input_dir / "notes.txt").write_text("not media", encoding="utf-8")

    backend = RecordingBackend()
    summary = BatchExtractor(
        make_settings(input_dir, data_dir),
        backend_factory=lambda: backend,
    ).run()

    assert summary.discovered == 2
    assert summary.completed == 2
    assert [path.relative_to(input_dir).as_posix() for path in backend.calls] == [
        "course/part 1/lesson.mp4",
        "overview.MKV",
    ]
    document = SubtitleDocument.model_validate_json(
        output_path(data_dir, "course/part 1/lesson.mp4").read_text(encoding="utf-8")
    )
    assert document.media_file == "course/part 1/lesson.mp4"


def test_second_scan_skips_completed_media_without_loading_backend(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, data_dir)
    first_backend = RecordingBackend()

    first = BatchExtractor(settings, backend_factory=lambda: first_backend).run()
    second = BatchExtractor(
        settings,
        backend_factory=lambda: (_ for _ in ()).throw(AssertionError("backend loaded")),
    ).run()

    assert first.completed == 1
    assert second.skipped == 1
    assert len(first_backend.calls) == 1


def test_video_log_records_source_job_directory_and_result(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    log_dir = tmp_path / "logs"
    media_path = input_dir / "course" / "lesson.mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(b"video")
    settings = make_settings(input_dir, data_dir, log_dir=log_dir)
    backend = RecordingBackend()

    first = BatchExtractor(settings, backend_factory=lambda: backend).run()
    second = BatchExtractor(settings, backend_factory=lambda: backend).run()
    records = read_video_log(log_dir)
    expected_job_dir = output_path(data_dir, "course/lesson.mp4").parent

    assert first.completed == 1
    assert second.skipped == 1
    assert [record["status"] for record in records] == [
        "processing",
        "completed",
        "skipped",
    ]
    assert records[0]["event"] == "started"
    assert records[1]["video"] == "course/lesson.mp4"
    assert records[1]["media_path"] == str(media_path)
    assert records[1]["job_dir"] == str(expected_job_dir)
    assert records[1]["output_path"] == str(expected_job_dir / "source.subtitle.json")


def test_video_log_records_failure_and_error(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    log_dir = tmp_path / "logs"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, data_dir, log_dir=log_dir)

    summary = BatchExtractor(
        settings,
        backend_factory=lambda: RecordingBackend(fail=True),
    ).run()
    records = read_video_log(log_dir)

    assert summary.failed == 1
    assert [record["status"] for record in records] == ["processing", "failed"]
    assert records[-1]["video"] == "demo.mp4"
    assert records[-1]["event"] == "result"
    assert records[-1]["error"] == "RuntimeError: synthetic ASR failure"


def test_source_change_reprocesses_completed_media(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    media_path = input_dir / "demo.mp4"
    media_path.write_bytes(b"first")
    settings = make_settings(input_dir, data_dir)
    backend = RecordingBackend()

    BatchExtractor(settings, backend_factory=lambda: backend).run()
    media_path.write_bytes(b"second version")
    summary = BatchExtractor(settings, backend_factory=lambda: backend).run()

    assert summary.completed == 1
    assert len(backend.calls) == 2


def test_sidecar_audio_change_reprocesses_completed_media(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    sidecar_path = input_dir / "demo.m4a"
    sidecar_path.write_bytes(b"first audio")
    settings = make_settings(input_dir, data_dir)
    backend = RecordingBackend()

    BatchExtractor(settings, backend_factory=lambda: backend).run()
    sidecar_path.write_bytes(b"second audio version")
    summary = BatchExtractor(settings, backend_factory=lambda: backend).run()

    assert summary.completed == 1
    assert len(backend.calls) == 2


def test_profile_change_reprocesses_completed_media(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    backend = RecordingBackend()

    BatchExtractor(
        make_settings(input_dir, data_dir, profile_version=1),
        backend_factory=lambda: backend,
    ).run()
    summary = BatchExtractor(
        make_settings(input_dir, data_dir, profile_version=2),
        backend_factory=lambda: backend,
    ).run()

    assert summary.completed == 1
    assert len(backend.calls) == 2


def test_corrupt_output_is_not_treated_as_complete(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, data_dir)
    backend = RecordingBackend()

    BatchExtractor(settings, backend_factory=lambda: backend).run()
    output_path(data_dir, "demo.mp4").write_text("{broken", encoding="utf-8")
    summary = BatchExtractor(settings, backend_factory=lambda: backend).run()

    assert summary.completed == 1
    assert len(backend.calls) == 2


def test_failure_records_state_and_stops_after_max_attempts(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, data_dir, max_attempts=1)
    backend = RecordingBackend(fail=True)

    first = BatchExtractor(settings, backend_factory=lambda: backend).run()
    second = BatchExtractor(settings, backend_factory=lambda: backend).run()
    state_path = output_path(data_dir, "demo.mp4").with_name("extract.state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))

    assert first.failed == 1
    assert second.failed == 1
    assert len(backend.calls) == 1
    assert state["status"] == "failed"
    assert state["error"]["type"] == "RuntimeError"


def test_unsettled_media_is_deferred_without_loading_backend(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "uploading.mp4").write_bytes(b"video")

    summary = BatchExtractor(
        make_settings(input_dir, data_dir, file_settle_seconds=3600),
        backend_factory=lambda: (_ for _ in ()).throw(AssertionError("backend loaded")),
    ).run()

    assert summary.deferred == 1


def test_active_lock_prevents_duplicate_processing(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    job_id = job_id_for("demo.mp4")
    lock_path = data_dir / "locks" / f"{job_id}.extract.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(
        json.dumps({"host": socket.gethostname(), "pid": os.getpid()}),
        encoding="utf-8",
    )

    summary = BatchExtractor(
        make_settings(input_dir, data_dir),
        backend_factory=lambda: (_ for _ in ()).throw(AssertionError("backend loaded")),
    ).run()

    assert summary.busy == 1


def test_stale_lock_is_recovered(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    job_id = job_id_for("demo.mp4")
    lock_path = data_dir / "locks" / f"{job_id}.extract.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(
        json.dumps({"host": socket.gethostname(), "pid": 999_999_999}),
        encoding="utf-8",
    )
    os.utime(lock_path, (1, 1))
    backend = RecordingBackend()

    summary = BatchExtractor(
        make_settings(input_dir, data_dir, stale_lock_seconds=1),
        backend_factory=lambda: backend,
    ).run()

    assert summary.completed == 1
    assert not lock_path.exists()


def test_source_changed_during_transcription_is_not_published(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    data_dir = tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    backend = MutatingBackend()

    summary = BatchExtractor(
        make_settings(input_dir, data_dir),
        backend_factory=lambda: backend,
    ).run()
    source_output = output_path(data_dir, "demo.mp4")
    state = json.loads(source_output.with_name("extract.state.json").read_text(encoding="utf-8"))

    assert summary.failed == 1
    assert not source_output.exists()
    assert state["status"] == "failed"
    assert "changed during transcription" in state["error"]["message"]


def test_segmentation_settings_change_extraction_profile(tmp_path: Path) -> None:
    from subtitle_extractor.batch import build_profile

    settings = make_settings(tmp_path / "input", tmp_path / "data")
    original = build_profile(settings).fingerprint
    settings.subtitle_max_seconds = 4
    assert build_profile(settings).fingerprint != original
    settings.subtitle_max_seconds = 6
    settings.silence_floor_db = -60
    assert build_profile(settings).fingerprint != original


def test_reextraction_failure_retains_previous_source_document(tmp_path: Path) -> None:
    input_dir, data_dir = tmp_path / "input", tmp_path / "data"
    input_dir.mkdir()
    (input_dir / "demo.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, data_dir)
    assert BatchExtractor(settings, backend_factory=lambda: RecordingBackend()).run().completed == 1
    output = output_path(data_dir, "demo.mp4")
    before = output.read_bytes()
    settings.subtitle_max_seconds = 4
    assert (
        BatchExtractor(settings, backend_factory=lambda: RecordingBackend(fail=True)).run().failed
        == 1
    )
    assert output.read_bytes() == before
    state = json.loads((output.parent / "extract.state.json").read_text())
    assert state["status"] == "failed"


def test_extract_one_only_touches_selected_video(tmp_path):
    input_dir, data_dir = tmp_path / "input", tmp_path / "data"
    input_dir.mkdir()
    for name in ["first.mp4", "Let's paint.mp4"]:
        (input_dir / name).write_bytes(b"video")
    backend = RecordingBackend()
    summary = BatchExtractor(make_settings(input_dir, data_dir), lambda: backend).run_one(
        "Let's paint.mp4"
    )
    assert summary.completed == 1
    assert backend.calls == [input_dir / "Let's paint.mp4"]
    assert not output_path(data_dir, "first.mp4").parent.exists()


def test_filtered_scan_preserves_completed_jobs_even_after_profile_change(tmp_path):
    input_dir, data_dir = tmp_path / "input", tmp_path / "data"
    input_dir.mkdir()
    settings = make_settings(input_dir, data_dir)
    for name in ["done.mp4", "pending.mp4", "failed.mp4"]:
        (input_dir / name).write_bytes(b"video")
    assert BatchExtractor(settings, lambda: RecordingBackend()).run().completed == 3
    done_path = output_path(data_dir, "done.mp4").with_name("extract.state.json")
    before = done_path.read_bytes()
    for name, status in [("pending.mp4", "pending"), ("failed.mp4", "failed")]:
        path = output_path(data_dir, name).with_name("extract.state.json")
        value = json.loads(path.read_text())
        value["status"] = status
        path.write_text(json.dumps(value))
    (input_dir / "unseen.mp4").write_bytes(b"video")
    settings.profile_version += 1
    backend = RecordingBackend()
    summary = BatchExtractor(settings, lambda: backend).run({"pending", "failed"})
    assert summary.discovered == summary.completed == 2
    assert sorted(p.name for p in backend.calls) == ["failed.mp4", "pending.mp4"]
    assert done_path.read_bytes() == before
    assert not output_path(data_dir, "unseen.mp4").parent.exists()


def test_extract_one_rejects_escape_and_outside_symlink(tmp_path):
    import pytest

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"video")
    (input_dir / "link.mp4").symlink_to(outside)
    extractor = BatchExtractor(
        make_settings(input_dir, tmp_path / "data"), lambda: RecordingBackend()
    )
    for path in ["../outside.mp4", str(outside), "link.mp4", "missing.mp4"]:
        with pytest.raises(ValueError):
            extractor.run_one(path)
    assert not (tmp_path / "data").exists()


def test_job_backend_receives_fingerprints_and_job_directory(tmp_path):
    class JobBackend(RecordingBackend):
        def transcribe_job(self, media, language, **context):
            self.context = context
            return super().transcribe(media, language)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "video.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, tmp_path / "data")
    backend = JobBackend()
    extractor = BatchExtractor(settings, lambda: backend)
    assert extractor.run_one("video.mp4").completed == 1
    assert backend.context["job_dir"] == output_path(settings.data_dir, "video.mp4").parent
    assert backend.context["profile_fingerprint"] == extractor.profile.fingerprint
    assert len(backend.context["source_fingerprint"]) == 64


def test_quality_report_tracks_publication_and_late_source_change(tmp_path):
    import hashlib

    from subtitle_extractor.asr.quality import QualityReport, atomic_write

    class ReportingBackend(RecordingBackend):
        mutate = False

        def transcribe_job(self, media, language, **context):
            atomic_write(
                context["job_dir"] / "extract.quality.json",
                QualityReport(
                    source_fingerprint=context["source_fingerprint"],
                    profile_fingerprint=context["profile_fingerprint"],
                    status="recognized",
                ),
            )
            doc = super().transcribe(media, language)
            if self.mutate:
                media.write_bytes(media.read_bytes() + b"changed")
            return doc

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    media = input_dir / "video.mp4"
    media.write_bytes(b"video")
    settings = make_settings(input_dir, tmp_path / "data")
    backend = ReportingBackend()
    extractor = BatchExtractor(settings, lambda: backend)
    assert extractor.run_one("video.mp4").completed == 1
    output = output_path(settings.data_dir, "video.mp4")
    before = output.read_bytes()
    report_path = output.parent / "extract.quality.json"
    quality = json.loads(report_path.read_text())
    assert quality["status"] == "complete"
    assert quality["published_source_sha256"] == hashlib.sha256(before).hexdigest()
    settings.profile_version += 1
    backend.mutate = True
    assert BatchExtractor(settings, lambda: backend).run_one("video.mp4").failed == 1
    assert output.read_bytes() == before
    quality = json.loads(report_path.read_text())
    assert quality["status"] == "failed"
    assert quality["published_source_sha256"] is None


class QualityFailingBackend(RecordingBackend):
    def transcribe_job(self, media, language, **context):
        from subtitle_extractor.asr.quality import RecognitionError

        self.calls.append(media)
        raise RecognitionError("Sentence fallback changed transcript")

    def tolerate(self, media, language, **context):
        from subtitle_extractor.asr.quality import QualityReport, atomic_write

        atomic_write(
            context["job_dir"] / "extract.quality.json",
            QualityReport(
                source_fingerprint=context["source_fingerprint"],
                profile_fingerprint=context["profile_fingerprint"],
                needs_review=True,
            ),
        )
        return super().transcribe(media, language)


def test_third_quality_failure_completes_with_review_and_preserves_contract(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "video.mp4").write_bytes(b"video")
    settings = make_settings(input_dir, tmp_path / "data", max_attempts=3)
    backend = QualityFailingBackend()
    backend.transcribe_job_best_effort = backend.tolerate
    extractor = BatchExtractor(settings, lambda: backend)
    assert extractor.run_one("video.mp4").failed == 1
    assert extractor.run_one("video.mp4").failed == 1
    assert extractor.run_one("video.mp4").completed == 1
    output = output_path(settings.data_dir, "video.mp4")
    state = json.loads(output.with_name("extract.state.json").read_text())
    quality = json.loads(output.with_name("extract.quality.json").read_text())
    assert state["attempt"] == 3 and state["status"] == "complete"
    assert quality["needs_review"] and quality["published_source_sha256"]
    assert (
        SubtitleDocument.model_validate_json(output.read_text()).schema_version
        == "subtitle-document/v1"
    )
    assert extractor.run_one("video.mp4").skipped == 1
    assert len(backend.calls) == 4


def test_existing_three_failures_enter_best_effort_but_changed_source_resets(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    media = input_dir / "video.mp4"
    media.write_bytes(b"video")
    settings = make_settings(input_dir, tmp_path / "data", max_attempts=3)
    backend = QualityFailingBackend()
    extractor = BatchExtractor(settings, lambda: backend)
    for _ in range(3):
        assert extractor.run_one("video.mp4").failed == 1
    backend.transcribe_job_best_effort = backend.tolerate
    assert extractor.run_one("video.mp4").completed == 1
    assert len(backend.calls) == 4  # No fourth strict attempt.
    media.write_bytes(b"new video")
    assert extractor.run_one("video.mp4").failed == 1
    state = json.loads(
        output_path(settings.data_dir, "video.mp4").with_name("extract.state.json").read_text()
    )
    assert state["attempt"] == 1


def test_infrastructure_failure_does_not_enter_best_effort(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "video.mp4").write_bytes(b"video")
    backend = RecordingBackend(fail=True)
    backend.transcribe_job = lambda media, language, **context: backend.transcribe(media, language)
    backend.transcribe_job_best_effort = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("must not tolerate GPU or audio errors")
    )
    extractor = BatchExtractor(
        make_settings(input_dir, tmp_path / "data", max_attempts=1), lambda: backend
    )
    assert extractor.run_one("video.mp4").failed == 1
    assert extractor.run_one("video.mp4").failed == 1
    assert len(backend.calls) == 1

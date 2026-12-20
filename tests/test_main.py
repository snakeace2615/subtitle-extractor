from subtitle_extractor import main
from subtitle_extractor.batch import BatchSummary
from subtitle_extractor.config import Settings


def test_selected_commands_mount_before_running(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, input_dir=tmp_path / "input", data_dir=tmp_path / "data")
    events = []
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "ensure_input_mount", lambda s: events.append("mount"))

    class FakeExtractor:
        def __init__(self, settings):
            events.append("init")

        def run_one(self, path):
            events.append(path)
            return BatchSummary(discovered=1, completed=1)

        def run(self, statuses=None):
            events.append(statuses)
            return BatchSummary()

    monkeypatch.setattr(main, "BatchExtractor", FakeExtractor)
    assert main.main(["extract-one", "video.mp4"]) == 0
    assert events == ["mount", "init", "video.mp4"]
    events.clear()
    assert main.main(["scan", "--status", "pending", "--status", "failed"]) == 0
    assert events == ["mount", "init", {"pending", "failed"}]


def test_mount_failure_never_starts_selected_task(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: Settings(_env_file=None))

    def fail(_):
        raise RuntimeError("mount unavailable")

    monkeypatch.setattr(main, "ensure_input_mount", fail)
    monkeypatch.setattr(
        main, "BatchExtractor", lambda _: (_ for _ in ()).throw(AssertionError("started"))
    )
    assert main.main(["extract-one", "video.mp4"]) == 2

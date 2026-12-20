from pathlib import Path
from subprocess import CompletedProcess

import pytest

from subtitle_extractor.config import Settings
from subtitle_extractor.mounting import MountError, ensure_input_mount


def make_settings(target: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "input_dir": target,
        "input_mount_source": r"Y:\media",
        "input_mount_type": "drvfs",
        "input_mount_options": "ro",
    }
    values.update(overrides)
    return Settings(**values)


def test_already_mounted_input_is_left_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "media"
    target.mkdir()
    monkeypatch.setattr("subtitle_extractor.mounting.os.path.ismount", lambda path: True)

    def unexpected_run(*args: object, **kwargs: object) -> CompletedProcess[object]:
        raise AssertionError("mount command should not run")

    monkeypatch.setattr("subtitle_extractor.mounting.subprocess.run", unexpected_run)

    assert ensure_input_mount(make_settings(target)) is False


def test_unmounted_input_is_mounted_before_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "media"
    mount_checks = iter([False, True])
    commands: list[list[str]] = []
    monkeypatch.setattr(
        "subtitle_extractor.mounting.os.path.ismount", lambda path: next(mount_checks)
    )
    monkeypatch.setattr("subtitle_extractor.mounting.os.geteuid", lambda: 1000)

    def successful_run(command: list[str], check: bool) -> CompletedProcess[str]:
        commands.append(command)
        return CompletedProcess(command, 0)

    monkeypatch.setattr("subtitle_extractor.mounting.subprocess.run", successful_run)

    assert ensure_input_mount(make_settings(target)) is True
    assert target.is_dir()
    assert commands == [["sudo", "mount", "-t", "drvfs", "-o", "ro", r"Y:\media", str(target)]]


def test_failed_mount_stops_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "media"
    monkeypatch.setattr("subtitle_extractor.mounting.os.path.ismount", lambda path: False)
    monkeypatch.setattr("subtitle_extractor.mounting.os.geteuid", lambda: 0)
    monkeypatch.setattr(
        "subtitle_extractor.mounting.subprocess.run",
        lambda command, check: CompletedProcess(command, 32),
    )

    with pytest.raises(MountError, match="mount exited with status 32"):
        ensure_input_mount(make_settings(target))


def test_empty_mount_source_disables_automatic_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_check(path: Path) -> bool:
        raise AssertionError("mount point should not be checked")

    monkeypatch.setattr("subtitle_extractor.mounting.os.path.ismount", unexpected_check)

    assert ensure_input_mount(make_settings(tmp_path / "media", input_mount_source="")) is False

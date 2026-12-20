from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from subtitle_extractor.config import Settings

LOGGER = logging.getLogger(__name__)


class MountError(RuntimeError):
    """Raised when the configured input directory cannot be mounted."""


def ensure_input_mount(settings: Settings) -> bool:
    """Mount the configured media source when needed.

    Returns True when this call mounted the source and False when mounting was
    disabled or the target was already a mount point.
    """
    source = (settings.input_mount_source or "").strip()
    if not source:
        return False

    target = settings.input_dir.expanduser().resolve()
    if target.exists() and not target.is_dir():
        raise MountError(f"Input mount target is not a directory: {target}")
    if os.path.ismount(target):
        LOGGER.info("Input directory is already mounted: %s", target)
        return False

    target.mkdir(parents=True, exist_ok=True)
    command = _mount_command(settings, source, target)
    LOGGER.info("Mounting media source %s at %s", source, target)
    try:
        result = subprocess.run(command, check=False)
    except OSError as exc:
        raise MountError(f"Could not start mount command: {exc}") from exc

    if result.returncode != 0:
        raise MountError(
            f"Could not mount media source {source!r} at {target} "
            f"(mount exited with status {result.returncode})"
        )
    if not os.path.ismount(target):
        raise MountError(f"Mount command completed but {target} is not a mount point")

    LOGGER.info("Mounted media source %s at %s", source, target)
    return True


def _mount_command(settings: Settings, source: str, target: Path) -> list[str]:
    command = [] if os.geteuid() == 0 else ["sudo"]
    command.extend(["mount", "-t", settings.input_mount_type])
    options = settings.input_mount_options.strip()
    if options:
        command.extend(["-o", options])
    command.extend([source, str(target)])
    return command

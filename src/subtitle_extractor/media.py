from __future__ import annotations

from pathlib import Path


def find_sidecar_audio(media_path: Path) -> Path | None:
    """Return a same-directory, same-stem M4A sidecar when one exists."""
    exact_path = media_path.with_suffix(".m4a")
    if exact_path != media_path and exact_path.is_file() and not exact_path.is_symlink():
        return exact_path

    try:
        candidates = (
            path
            for path in media_path.parent.iterdir()
            if path != media_path
            and path.stem == media_path.stem
            and path.suffix.lower() == ".m4a"
            and path.is_file()
            and not path.is_symlink()
        )
        return min(candidates, key=lambda path: path.name)
    except (OSError, ValueError):
        return None

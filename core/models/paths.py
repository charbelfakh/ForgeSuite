"""Filesystem helpers for model training (Qt-free)."""

from __future__ import annotations

from pathlib import Path

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_image_paths(folder: Path | str) -> list[str]:
    """Return sorted image file paths under *folder* (non-recursive)."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Training folder not found: {root}")
    paths = sorted(
        str(path)
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No training images found in {root}")
    return paths

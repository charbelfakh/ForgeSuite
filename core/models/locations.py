"""Default on-disk locations for the model registry (Qt-free)."""

from __future__ import annotations

import sys
from pathlib import Path


def app_base_dir() -> Path:
    """Project root in dev, executable folder when frozen."""
    from core.logging_setup import app_base_dir as _app_base_dir

    return _app_base_dir()


def bundled_base_dir() -> Path | None:
    """PyInstaller bundle root (``sys._MEIPASS``) when frozen, else ``None``.

    Weights bundled into the build via the spec's ``datas`` land under this dir
    (e.g. ``<_MEIPASS>/models/<uuid>/best.pt``).
    """
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
    return None


def weights_search_base_dirs() -> list[Path]:
    """Base dirs to resolve a relative weights path against, in priority order.

    1. ``app_base_dir()`` — next to the executable (user-placed / trained weights).
    2. ``bundled_base_dir()`` — weights shipped inside the frozen build.
    """
    bases: list[Path] = [app_base_dir()]
    bundled = bundled_base_dir()
    if bundled is not None:
        bases.append(bundled)
    return bases


def models_root(base: Path | None = None) -> Path:
    return (base or app_base_dir()) / "models"


def manifest_path(base: Path | None = None) -> Path:
    return models_root(base) / "manifest.json"


def manifest_path(base: Path | None = None) -> Path:
    return models_root(base) / "manifest.json"


def thresholds_path(base: Path | None = None) -> Path:
    return (base or app_base_dir()) / "thresholds.json"

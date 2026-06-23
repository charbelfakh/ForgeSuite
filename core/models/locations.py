"""Default on-disk locations for the model registry (Qt-free)."""

from __future__ import annotations

from pathlib import Path


def app_base_dir() -> Path:
    """Project root in dev, executable folder when frozen."""
    from logging_setup import app_base_dir as _app_base_dir

    return _app_base_dir()


def models_root(base: Path | None = None) -> Path:
    return (base or app_base_dir()) / "models"


def manifest_path(base: Path | None = None) -> Path:
    return models_root(base) / "manifest.json"


def manifest_path(base: Path | None = None) -> Path:
    return models_root(base) / "manifest.json"


def thresholds_path(base: Path | None = None) -> Path:
    return (base or app_base_dir()) / "thresholds.json"

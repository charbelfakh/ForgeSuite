"""Tests for core.models.paths (Qt-free)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from core.models.paths import collect_image_paths


def test_collect_image_paths_returns_sorted_pngs(tmp_path: Path):
    for name in ("b.png", "a.png", "note.txt"):
        path = tmp_path / name
        if name.endswith(".png"):
            Image.new("RGB", (8, 8), color=(1, 2, 3)).save(path)
        else:
            path.write_text("skip", encoding="utf-8")

    paths = collect_image_paths(tmp_path)
    assert paths == [str(tmp_path / "a.png"), str(tmp_path / "b.png")]


def test_collect_image_paths_missing_folder(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="not found"):
        collect_image_paths(tmp_path / "missing")


def test_collect_image_paths_empty_folder(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No training images"):
        collect_image_paths(empty)

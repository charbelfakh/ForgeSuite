"""Tests for Source Image config resolution."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.pipeline.source_image import (
    advance_folder_source_index,
    auto_run_image_indices,
    folder_image_count,
    load_source_from_config,
    resolve_source_mode,
    source_summary,
)


def _write_png(path: Path, value: int) -> None:
    cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def test_load_source_from_file_config(tmp_path: Path):
    image_path = tmp_path / "one.png"
    _write_png(image_path, 120)
    bgr = load_source_from_config(
        {"source_mode": "file", "image_path": str(image_path)}
    )
    assert bgr.shape == (8, 8, 3)


def test_load_source_from_folder_config(tmp_path: Path):
    _write_png(tmp_path / "a.png", 10)
    _write_png(tmp_path / "b.png", 20)
    first = load_source_from_config(
        {"source_mode": "folder", "folder": str(tmp_path), "index": 0}
    )
    second = load_source_from_config(
        {"source_mode": "folder", "folder": str(tmp_path), "index": 1}
    )
    assert not np.array_equal(first, second)


def test_advance_folder_source_index_wraps(tmp_path: Path):
    _write_png(tmp_path / "a.png", 10)
    _write_png(tmp_path / "b.png", 20)
    config = {"source_mode": "folder", "folder": str(tmp_path), "index": 1}
    assert advance_folder_source_index(config) is True
    assert config["index"] == 0


def test_advance_folder_source_index_ignores_single_image_folder(tmp_path: Path):
    _write_png(tmp_path / "only.png", 10)
    config = {"source_mode": "folder", "folder": str(tmp_path), "index": 0}
    assert advance_folder_source_index(config) is False


def test_advance_folder_source_index_ignores_file_mode():
    config = {"source_mode": "file", "image_path": "x.png", "index": 0}
    assert advance_folder_source_index(config) is False


def test_source_summary_folder_shows_position(tmp_path: Path):
    _write_png(tmp_path / "a.png", 10)
    _write_png(tmp_path / "b.png", 20)
    summary = source_summary(
        {"source_mode": "folder", "folder": str(tmp_path), "index": 1}
    )
    assert "[2/2]" in summary
    assert folder_image_count(str(tmp_path)) == 2


def test_auto_run_image_indices_file_mode():
    assert auto_run_image_indices({"source_mode": "file", "image_path": "x.png"}) == [0]


def test_auto_run_image_indices_folder_mode(tmp_path: Path):
    _write_png(tmp_path / "a.png", 10)
    _write_png(tmp_path / "b.png", 20)
    _write_png(tmp_path / "c.png", 30)
    assert auto_run_image_indices(
        {"source_mode": "folder", "folder": str(tmp_path), "index": 0}
    ) == [0, 1, 2]


def test_auto_run_image_indices_empty_folder(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError, match="No images"):
        auto_run_image_indices({"source_mode": "folder", "folder": str(tmp_path)})


def test_resolve_source_mode_infers_folder_when_only_folder_is_set(tmp_path: Path):
    _write_png(tmp_path / "a.png", 10)
    _write_png(tmp_path / "b.png", 20)
    config = {"folder": str(tmp_path), "index": 0}
    assert resolve_source_mode(config) == "folder"
    assert auto_run_image_indices(config) == [0, 1]
    bgr = load_source_from_config(config)
    assert bgr.shape == (8, 8, 3)


def test_read_image_bgr_flattens_alpha_onto_white(tmp_path: Path):
    """Transparent PNG: transparent pixels become white (not raw black RGB)."""
    from core.pipeline.source_image import read_image_bgr

    # Opaque black square top-left; transparent elsewhere with black RGB underneath.
    bgra = np.zeros((10, 10, 4), dtype=np.uint8)
    bgra[0:5, 0:5, 3] = 255  # opaque black region
    path = tmp_path / "transp.png"
    assert cv2.imwrite(str(path), bgra)

    out = read_image_bgr(str(path))
    assert out.shape == (10, 10, 3)
    # Opaque black stays black; transparent region flattens to white.
    assert tuple(int(v) for v in out[0, 0]) == (0, 0, 0)
    assert tuple(int(v) for v in out[9, 9]) == (255, 255, 255)


def test_read_image_bgr_passthrough_3channel(tmp_path: Path):
    from core.pipeline.source_image import read_image_bgr

    img = np.full((6, 6, 3), 90, dtype=np.uint8)
    path = tmp_path / "plain.png"
    assert cv2.imwrite(str(path), img)
    out = read_image_bgr(str(path))
    assert out.shape == (6, 6, 3)
    assert int(out[0, 0, 0]) == 90


def test_read_image_bgr_grayscale_to_bgr(tmp_path: Path):
    from core.pipeline.source_image import read_image_bgr

    gray = np.full((6, 6), 120, dtype=np.uint8)
    path = tmp_path / "gray.png"
    assert cv2.imwrite(str(path), gray)
    out = read_image_bgr(str(path))
    assert out.shape == (6, 6, 3)


def test_read_image_bgr_missing_returns_none(tmp_path: Path):
    from core.pipeline.source_image import read_image_bgr

    assert read_image_bgr(str(tmp_path / "nope.png")) is None

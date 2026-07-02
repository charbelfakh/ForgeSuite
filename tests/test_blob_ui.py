"""Headless and light-Qt tests for Blob Analysis UI helpers."""

from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest

from core.blob_analysis import BlobInfo, detect_blobs
from core.pipeline.serialization import default_node_config
from ui.pipeline.blob_overlay import infer_background_size, neutral_background_for_blobs
from ui.pipeline.canvas import PALETTE_SECTIONS
from ui.pipeline.display_mapping import (
    letterbox_content_rect,
    norm_bbox_to_display_rect,
    norm_point_to_display,
    scaled_image_content_rect,
)


def _sample_blobs() -> list[BlobInfo]:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (40, 40), (255, 255, 255), thickness=-1)
    return detect_blobs(img, threshold_value=127.0, min_area=10)


def test_palette_sections_include_blob_analysis_group():
    section_titles = [title for title, _node_types in PALETTE_SECTIONS]
    assert "Blob Analysis" in section_titles
    blob_section = next(nodes for title, nodes in PALETTE_SECTIONS if title == "Blob Analysis")
    assert blob_section == ["BlobDetectNode", "BlobFilterNode"]

    outputs_section = next(nodes for title, nodes in PALETTE_SECTIONS if title == "Outputs")
    assert "BlobOverlayOutputNode" in outputs_section


def test_blob_node_default_configs_match_properties_fields():
    detect_cfg = default_node_config("BlobDetectNode")
    assert detect_cfg["threshold_mode"] == "binary"
    assert detect_cfg["threshold_value"] == 127.0
    assert detect_cfg["connectivity"] == 8
    assert "min_area" in detect_cfg
    assert "max_area" in detect_cfg

    filter_cfg = default_node_config("BlobFilterNode")
    assert filter_cfg["min_circularity"] == 0.0
    assert filter_cfg["max_circularity"] == 1.0


def test_letterbox_content_rect_centers_image():
    x, y, w, h = letterbox_content_rect(200, 100, 400, 400)
    assert w == pytest.approx(400.0)
    assert h == pytest.approx(200.0)
    assert x == pytest.approx(0.0)
    assert y == pytest.approx(100.0)


def test_norm_bbox_maps_to_display_coords():
    content = (10.0, 20.0, 200.0, 100.0)
    rect = norm_bbox_to_display_rect((0.1, 0.2, 0.5, 0.4), 100, 50, content)
    assert rect == pytest.approx((30.0, 40.0, 100.0, 40.0))


def test_norm_point_to_display():
    point = norm_point_to_display(0.25, 0.5, 80, 40, (0.0, 0.0, 160.0, 80.0))
    assert point == pytest.approx((40.0, 40.0))


def test_scaled_image_content_rect_matches_keep_aspect_pixmap():
    content = scaled_image_content_rect(200, 100, 400, 200)
    assert content == pytest.approx((0.0, 0.0, 400.0, 200.0))


def test_neutral_background_uses_blob_aspect():
    blobs = _sample_blobs()
    bg = neutral_background_for_blobs(blobs)
    assert bg.ndim == 3
    width, height = infer_background_size(blobs)
    assert bg.shape[1] == width
    assert bg.shape[0] == height


@pytest.fixture(scope="module")
def qapp():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 not installed")
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_result_label_blob_overlay_survives_resize(qapp):
    from ui.widgets import ResultLabel

    blobs = _sample_blobs()
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (40, 40), (255, 255, 255), thickness=-1)

    label = ResultLabel()
    label.resize(320, 240)
    label.set_blob_overlay(img, blobs, len(blobs))
    label._render()
    qapp.processEvents()
    first = label.pixmap()
    assert first is not None and not first.isNull()

    label.resize(640, 360)
    label._render()
    qapp.processEvents()
    second = label.pixmap()
    assert second is not None and not second.isNull()
    assert second.width() > first.width()
    assert second.height() > first.height()


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_result_label_blob_overlay_without_source_image(qapp):
    from ui.widgets import ResultLabel

    blobs = _sample_blobs()
    label = ResultLabel()
    label.resize(300, 300)
    label.set_blob_overlay(None, blobs, len(blobs))
    qapp.processEvents()
    pix = label.pixmap()
    assert pix is not None and not pix.isNull()


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_result_label_blob_overlay_refresh_on_second_selection(qapp):
    from ui.widgets import ResultLabel

    blobs_a = _sample_blobs()
    blobs_b = [BlobInfo((0.0, 0.0, 0.1, 0.1), 100, (0.05, 0.05), 0.5)]

    label = ResultLabel()
    label.resize(280, 280)
    label.set_blob_overlay(None, blobs_a, len(blobs_a))
    qapp.processEvents()
    first = label.pixmap()
    assert first is not None

    label.set_blob_overlay(None, blobs_b, len(blobs_b))
    qapp.processEvents()
    second = label.pixmap()
    assert second is not None
    assert second.cacheKey() != first.cacheKey()

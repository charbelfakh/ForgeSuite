"""Tests for caliper inspection zone helpers."""

from __future__ import annotations

import numpy as np
import pytest

from core import NormRect
from core.caliper_zones import (
    bgr_with_caliper_zones_overlay,
    caliper_scan_bands_from_config,
    norm_rect_to_scan_band,
    scan_band_to_norm_rect,
)
from core.pipeline.serialization import SerializedEdge, SerializedNode
from core.pipeline.topology import resolve_caliper_picker_image


def test_norm_rect_to_horizontal_scan_band():
    band = norm_rect_to_scan_band(NormRect(0.1, 0.4, 0.8, 0.2), image_width=200, image_height=100)
    assert band.y1 == pytest.approx(band.y2)
    assert band.x1 == pytest.approx(0.1)
    assert band.x2 == pytest.approx(0.9)
    assert band.band_width == 20


def test_scan_band_roundtrip_preserves_zone_extent():
    roi = NormRect(0.2, 0.3, 0.5, 0.1)
    band = norm_rect_to_scan_band(roi, image_width=100, image_height=80)
    restored = scan_band_to_norm_rect(band, 100, 80)
    assert restored.x == pytest.approx(roi.x, abs=0.02)
    assert restored.width == pytest.approx(roi.width, abs=0.02)
    assert restored.y == pytest.approx(roi.y, abs=0.02)
    assert restored.height == pytest.approx(roi.height, abs=0.02)


def test_caliper_angle_config_yields_two_bands():
    bands = caliper_scan_bands_from_config(
        "CaliperAngleNode",
        {"mode": "two_line", "x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.2},
    )
    assert len(bands) == 2


def test_bgr_with_caliper_zones_overlay_draws_without_error():
    image = np.zeros((60, 120, 3), dtype=np.uint8)
    bands = caliper_scan_bands_from_config("CaliperPositionNode", {})
    overlay = bgr_with_caliper_zones_overlay(image, bands, labels=["Scan zone"])
    assert overlay.shape == image.shape
    assert overlay.sum() > 0


def test_resolve_caliper_picker_image_through_crop():
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, 40:80] = 255
    nodes = [
        SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode(
            "roi",
            "RoiRectangleNode",
            0.0,
            0.0,
            {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5},
        ),
        SerializedNode("crop", "CropNode", 0.0, 0.0, {}),
        SerializedNode("caliper", "CaliperDistanceNode", 0.0, 0.0, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "crop", "image"),
        SerializedEdge("source", "image", "roi", "image"),
        SerializedEdge("roi", "roi", "crop", "roi"),
        SerializedEdge("crop", "image", "caliper", "image"),
    ]
    resolved = resolve_caliper_picker_image(
        nodes,
        edges,
        "caliper",
        {"source": image},
    )
    assert resolved.shape[0] > 0 and resolved.shape[1] > 0


def test_resolve_caliper_picker_image_through_blur():
    """A caliper fed through an image→image transform resolves to the source image."""
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, 40:80] = 255
    nodes = [
        SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("blur", "BlurNode", 0.0, 0.0, {}),
        SerializedNode("caliper", "CaliperDistanceNode", 0.0, 0.0, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "blur", "image"),
        SerializedEdge("blur", "image", "caliper", "image"),
    ]
    resolved = resolve_caliper_picker_image(nodes, edges, "caliper", {"source": image})
    assert resolved.shape == image.shape

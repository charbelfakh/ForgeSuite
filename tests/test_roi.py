"""Tests for ROI configuration and cropping."""

from __future__ import annotations

import numpy as np

from core import NormRect, crop_norm
from core.roi import (
    ROI_CIRCLE,
    ROI_FREEHAND,
    ROI_RECTANGLE,
    crop_from_roi_config,
    normalize_roi_config,
    rectangle_config_from_norm_rect,
    roi_summary,
)


def _solid(h: int = 64, w: int = 64, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_migrate_legacy_rect_config():
    cfg = normalize_roi_config({"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4})
    assert cfg["roi_type"] == ROI_RECTANGLE
    assert cfg["center_x"] == 0.35
    assert cfg["center_y"] == 0.4


def test_axis_aligned_rectangle_matches_crop_norm():
    rect = NormRect(0.1, 0.1, 0.6, 0.6)
    image = _solid()
    expected = crop_norm(image, rect)
    actual = crop_from_roi_config(image, rectangle_config_from_norm_rect(rect))
    assert expected is not None and actual is not None
    assert np.array_equal(expected, actual)


def test_circle_and_freehand_crop():
    image = _solid()
    circle = crop_from_roi_config(
        image,
        {"roi_type": ROI_CIRCLE, "center_x": 0.5, "center_y": 0.5, "radius": 0.2},
    )
    assert circle is not None
    assert circle.shape[0] > 5 and circle.shape[1] > 5

    freehand = crop_from_roi_config(
        image,
        {
            "roi_type": ROI_FREEHAND,
            "points": [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        },
    )
    assert freehand is not None


def test_migrate_crop_roi_document():
    from core.pipeline.serialization import PipelineDocument, SerializedEdge, SerializedNode, document_from_dict

    payload = {
        "version": 1,
        "nodes": [
            {"id": "crop", "type": "CropRoiNode", "x": 0, "y": 0, "config": {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}},
            {"id": "src", "type": "SourceImageNode", "x": 0, "y": 0, "config": {}},
        ],
        "edges": [
            {"from_node": "src", "from_port": "image", "to_node": "crop", "to_port": "image"},
        ],
    }
    doc = document_from_dict(payload)
    types = {node.id: node.type for node in doc.nodes}
    assert types["crop"] == "CropNode"
    assert types["crop_roi"] == "RoiRectangleNode"
    assert SerializedEdge("crop_roi", "roi", "crop", "roi") in doc.edges
    assert SerializedEdge("src", "image", "crop_roi", "image") in doc.edges


def test_circle_rotation_normalized():
    cfg = normalize_roi_config(
        {"roi_type": ROI_CIRCLE, "center_x": 0.5, "center_y": 0.5, "radius": 0.2, "rotation_deg": 45.0}
    )
    assert cfg["rotation_deg"] == 45.0


def test_keep_mode_outer_zeros_inside():
    image = _solid(64, 64, value=200)
    inner = crop_from_roi_config(
        image,
        {"roi_type": ROI_CIRCLE, "center_x": 0.5, "center_y": 0.5, "radius": 0.2, "keep_mode": "inner"},
    )
    outer = crop_from_roi_config(
        image,
        {"roi_type": ROI_CIRCLE, "center_x": 0.5, "center_y": 0.5, "radius": 0.2, "keep_mode": "outer"},
    )
    assert inner is not None and outer is not None
    assert outer.shape == image.shape
    cy, cx = 32, 32
    assert inner[inner.shape[0] // 2, inner.shape[1] // 2, 0] == 200
    assert outer[cy, cx, 0] == 0
    assert outer[0, 0, 0] == 200


def test_combine_inner_square_outer_circle_annulus():
    """Intersection of inner rect and outer circle yields a square ring."""
    from core.roi import _roi_keep_mask_full, combine_roi_configs

    image = _solid(64, 64, value=100)
    square = {
        "roi_type": ROI_RECTANGLE,
        "center_x": 0.5,
        "center_y": 0.5,
        "width": 0.5,
        "height": 0.5,
        "rotation_deg": 0.0,
        "keep_mode": "inner",
    }
    circle = {
        "roi_type": ROI_CIRCLE,
        "center_x": 0.5,
        "center_y": 0.5,
        "radius": 0.15,
        "rotation_deg": 0.0,
        "keep_mode": "outer",
    }
    combined = combine_roi_configs(square, circle, mode="intersection")
    mask = _roi_keep_mask_full(image, combined)
    cy, cx = 32, 32
    assert mask[cy, cx] == 0
    assert mask[20, 20] == 255

    crop = crop_from_roi_config(image, combined)
    assert crop is not None
    # Center of circle should be zeroed in the cropped output.
    mid_y = crop.shape[0] // 2
    mid_x = crop.shape[1] // 2
    assert crop[mid_y, mid_x, 0] == 0
    assert crop[0, 0, 0] == 100


def test_combine_roi_union_and_intersection():
    rect = {
        "roi_type": ROI_RECTANGLE,
        "center_x": 0.5,
        "center_y": 0.5,
        "width": 0.4,
        "height": 0.4,
        "rotation_deg": 0.0,
        "keep_mode": "inner",
    }
    circle = {
        "roi_type": ROI_CIRCLE,
        "center_x": 0.7,
        "center_y": 0.7,
        "radius": 0.15,
        "rotation_deg": 0.0,
        "keep_mode": "inner",
    }
    from core.roi import ROI_COMBINED, combine_roi_configs

    union = combine_roi_configs(rect, circle, mode="union")
    assert union["roi_type"] == ROI_COMBINED
    assert len(union["parts"]) == 2

    image = _solid(64, 64, value=100)
    union_crop = crop_from_roi_config(image, union)
    assert union_crop is not None

    overlap_rect = {
        "roi_type": ROI_RECTANGLE,
        "center_x": 0.5,
        "center_y": 0.5,
        "width": 0.6,
        "height": 0.6,
        "rotation_deg": 0.0,
        "keep_mode": "inner",
    }
    overlap_circle = {
        "roi_type": ROI_CIRCLE,
        "center_x": 0.5,
        "center_y": 0.5,
        "radius": 0.2,
        "rotation_deg": 0.0,
        "keep_mode": "inner",
    }
    intersection = combine_roi_configs(overlap_rect, overlap_circle, mode="intersection")
    inter_crop = crop_from_roi_config(image, intersection)
    assert inter_crop is not None
    assert inter_crop.shape[0] <= union_crop.shape[0]


def test_roi_combine_node_runtime():
    from core.pipeline.node import RoiCircleNode, RoiCombineNode, RoiRectangleNode
    from core.pipeline.types import PipelineValue

    rect = RoiRectangleNode("rect", {"center_x": 0.5, "center_y": 0.5, "width": 0.4, "height": 0.4})
    circle = RoiCircleNode("circle", {"center_x": 0.7, "center_y": 0.7, "radius": 0.15})
    combine = RoiCombineNode("combine", mode="intersection")
    image = _solid()

    rect_out = rect.run({"image": PipelineValue("image", image)})
    circle_out = circle.run({"image": PipelineValue("image", image)})
    combined = combine.run(
        {
            "roi_a": rect_out["roi"],
            "roi_b": circle_out["roi"],
        }
    )
    roi = combined["roi"].data
    assert roi["roi_type"] == "combined"
    assert len(roi["parts"]) == 2
    crop = crop_from_roi_config(image, roi)
    assert crop is not None


def test_keep_mode_summary():
    assert "circle" in roi_summary({"roi_type": ROI_CIRCLE, "center_x": 0.5, "center_y": 0.5, "radius": 0.2})
    assert "free-hand" in roi_summary({"roi_type": ROI_FREEHAND, "points": [(0, 0), (1, 0), (1, 1)]})
    summary = roi_summary(
        {"roi_type": ROI_RECTANGLE, "center_x": 0.5, "center_y": 0.5, "width": 0.5, "height": 0.5, "keep_mode": "outer"}
    )
    assert "keep=outer" in summary

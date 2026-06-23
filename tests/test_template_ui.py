"""Headless and light-Qt tests for Template Matching UI helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import NormRect
from core.pipeline.serialization import default_node_config
from core.template_matching import (
    Match,
    apply_template_polygon_to_config,
    apply_template_roi_to_config,
    crop_polygon_norm,
    embed_template_in_config,
    resolve_template_bgr,
    template_polygon_from_config,
    template_roi_from_config,
)
from ui.pipeline.canvas import PALETTE_SECTIONS
from ui.pipeline.display_mapping import norm_point_to_display
from ui.pipeline.template_overlay import (
    infer_background_size,
    match_display_quad_norm,
    neutral_background_for_matches,
)
from ui.theme import KIND_COLORS


def _sample_match(*, angle_deg: float = 25.0) -> Match:
    return Match(
        bbox_norm=(0.2, 0.2, 0.3, 0.25),
        centroid_norm=(0.35, 0.325),
        angle_deg=angle_deg,
        scale=0.9,
        score=0.8,
        inlier_count=10,
    )


def test_palette_sections_include_template_matching_group():
    section_titles = [title for title, _node_types in PALETTE_SECTIONS]
    assert "Template Matching" in section_titles
    template_section = next(
        nodes for title, nodes in PALETTE_SECTIONS if title == "Template Matching"
    )
    assert template_section == ["TemplateMatchNode"]


def test_template_node_default_config_matches_properties_fields():
    cfg = default_node_config("TemplateMatchNode")
    assert cfg["detector"] == "orb"
    assert cfg["ratio_threshold"] == 0.75
    assert cfg["min_inliers"] == 4
    assert cfg["max_matches"] == 10
    assert "orb_fast_threshold" in cfg
    assert "template_image_b64" in cfg


def test_properties_embed_round_trip(tmp_path: Path):
    template = np.zeros((40, 60, 3), dtype=np.uint8)
    cv2.rectangle(template, (8, 8), (52, 32), (200, 200, 200), -1)
    image_path = tmp_path / "template.png"
    cv2.imwrite(str(image_path), template)

    config = default_node_config("TemplateMatchNode")
    config["template_path"] = str(image_path)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    embedded = embed_template_in_config(config, bgr=bgr)
    assert embedded["template_image_b64"]
    restored = resolve_template_bgr(embedded)
    assert restored.shape == template.shape


def test_apply_template_roi_crops_and_stores_roi(tmp_path: Path):
    source = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.rectangle(source, (30, 20), (90, 70), (180, 180, 180), -1)
    image_path = tmp_path / "source.png"
    cv2.imwrite(str(image_path), source)

    config = default_node_config("TemplateMatchNode")
    roi = NormRect(0.25, 0.2, 0.5, 0.5)
    embedded = apply_template_roi_to_config(
        config,
        source_bgr=source,
        roi=roi,
        source_path=str(image_path),
    )
    assert embedded["template_path"] == str(image_path)
    assert embedded["template_roi_x"] == pytest.approx(0.25)
    assert embedded["template_roi_width"] == pytest.approx(0.5)
    crop = resolve_template_bgr(embedded)
    assert crop.shape[0] == 50
    assert crop.shape[1] == 60
    assert template_roi_from_config(embedded) == roi


def test_template_roi_from_config_missing_returns_none():
    assert template_roi_from_config({}) is None


def test_apply_template_polygon_crops_masked_region(tmp_path: Path):
    source = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.rectangle(source, (30, 20), (90, 70), (180, 180, 180), -1)
    image_path = tmp_path / "source.png"
    cv2.imwrite(str(image_path), source)

    points = [(0.25, 0.2), (0.75, 0.2), (0.75, 0.7), (0.25, 0.7)]
    config = default_node_config("TemplateMatchNode")
    embedded = apply_template_polygon_to_config(
        config,
        source_bgr=source,
        points_norm=points,
        source_path=str(image_path),
    )
    assert embedded["template_path"] == str(image_path)
    assert len(embedded["template_roi_points"]) >= 3
    assert "template_roi_x" not in embedded
    crop = resolve_template_bgr(embedded)
    assert crop.shape[0] >= 5 and crop.shape[1] >= 5
    assert int(crop.mean()) > 0
    assert template_polygon_from_config(embedded) is not None


def test_crop_polygon_norm_rejects_tiny_shapes():
    source = np.zeros((40, 40, 3), dtype=np.uint8)
    assert crop_polygon_norm(source, [(0.1, 0.1), (0.2, 0.1)]) is None


def test_template_polygon_from_rect_fallback():
    config = {
        "template_roi_x": 0.1,
        "template_roi_y": 0.2,
        "template_roi_width": 0.3,
        "template_roi_height": 0.4,
    }
    points = template_polygon_from_config(config)
    assert points is not None
    assert len(points) == 4
    assert points[0] == pytest.approx((0.1, 0.2))
    assert points[2][0] == pytest.approx(0.4)
    assert points[2][1] == pytest.approx(0.6)


def test_embed_template_replaces_existing_b64_when_bgr_provided():
    from core.template_matching import encode_image_b64

    old = np.zeros((10, 10, 3), dtype=np.uint8)
    new = np.full((24, 32, 3), 200, dtype=np.uint8)
    config = {
        "template_path": r"C:\old\template.png",
        "template_image_b64": encode_image_b64(old),
    }
    embedded = embed_template_in_config(config, bgr=new)
    restored = resolve_template_bgr(embedded)
    assert restored.shape == (24, 32, 3)
    assert int(restored.mean()) > 100


def test_match_quad_uses_pose_not_axis_aligned_bbox():
    match = _sample_match(angle_deg=35.0)
    quad = match_display_quad_norm(match)
    assert len(quad) == 4
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    axis_x0, axis_y0 = match.bbox_norm[0], match.bbox_norm[1]
    axis_x1 = axis_x0 + match.bbox_norm[2]
    axis_y1 = axis_y0 + match.bbox_norm[3]
    assert min(xs) < axis_x0 or max(xs) > axis_x1 or min(ys) < axis_y0 or max(ys) > axis_y1


def test_overlay_mapping_reuses_display_mapping_helpers():
    match = _sample_match(angle_deg=20.0)
    content = (10.0, 20.0, 200.0, 100.0)
    mapped = [
        norm_point_to_display(x, y, 400, 300, content)
        for x, y in match_display_quad_norm(match)
    ]
    assert len(mapped) == 4
    for x, y in mapped:
        assert 10.0 <= x <= 210.0
        assert 20.0 <= y <= 120.0


def test_theme_port_colors_are_distinct_from_blob_ports():
    blob_list = KIND_COLORS["blob_list"].getRgb()[:3]
    blob_count = KIND_COLORS["count"].getRgb()[:3]
    match_list = KIND_COLORS["match_list"].getRgb()[:3]
    pose = KIND_COLORS["pose"].getRgb()[:3]
    assert match_list != blob_list
    assert match_list != blob_count
    assert pose != blob_list
    assert pose != blob_count
    assert match_list != pose


def test_neutral_background_uses_match_aspect():
    matches = [_sample_match(), _sample_match(angle_deg=-15.0)]
    bg = neutral_background_for_matches(matches)
    width, height = infer_background_size(matches)
    assert bg.shape == (height, width, 3)


@pytest.fixture(scope="module")
def qapp():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 not installed")
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_result_label_match_overlay_survives_resize(qapp):
    from ui.widgets import ResultLabel

    matches = [_sample_match(angle_deg=30.0)]
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (140, 120), (180, 180, 180), -1)

    label = ResultLabel()
    label.resize(320, 240)
    label.set_match_overlay(img, matches, len(matches))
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
def test_result_label_match_overlay_without_source_image(qapp):
    from ui.widgets import ResultLabel

    label = ResultLabel()
    label.resize(300, 300)
    label.set_match_overlay(None, [], 0)
    qapp.processEvents()
    pix = label.pixmap()
    assert pix is not None and not pix.isNull()


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_result_label_match_overlay_refresh_on_selection_change(qapp):
    from ui.widgets import ResultLabel

    matches_a = [_sample_match(angle_deg=15.0)]
    matches_b = [_sample_match(angle_deg=-40.0)]

    label = ResultLabel()
    label.resize(280, 280)
    label.set_match_overlay(None, matches_a, len(matches_a))
    qapp.processEvents()
    first = label.pixmap()
    assert first is not None

    label.set_match_overlay(None, matches_b, len(matches_b))
    qapp.processEvents()
    second = label.pixmap()
    assert second is not None
    assert second.cacheKey() != first.cacheKey()


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_template_match_node_ports_stack_outputs_below_inputs(qapp):
    from ui.pipeline.canvas import NodeGraphicsItem

    node = NodeGraphicsItem("match", "TemplateMatchNode")
    image_in = node._input_ports["image"]
    roi_in = node._input_ports["roi_image"]
    match_out = node._output_ports["match_list"]
    count_out = node._output_ports["count"]
    pose_out = node._output_ports["pose"]

    assert image_in.pos().y() < roi_in.pos().y()
    assert roi_in.pos().y() < match_out.pos().y()
    assert match_out.pos().y() < count_out.pos().y()
    assert count_out.pos().y() < pose_out.pos().y()

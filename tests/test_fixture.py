"""Tests for core.fixture transforms and ROI repositioning (Qt-free)."""

from __future__ import annotations

import pytest

from core.fixture import (
    FixtureReference,
    FixtureTransform,
    fixture_transform,
    reference_from_pose,
)
from core.roi import (
    ROI_COMBINE_INTERSECTION,
    normalize_roi_config,
    transform_roi_config,
)
from core.template_matching import Pose


def test_reference_from_pose_captures_centroid_and_angle():
    ref = reference_from_pose(Pose(centroid_norm=(0.42, 0.58), angle_deg=17.0, scale=1.0))
    assert ref.cx_norm == pytest.approx(0.42)
    assert ref.cy_norm == pytest.approx(0.58)
    assert ref.angle_deg == pytest.approx(17.0)


def test_fixture_transform_offset_and_angle():
    pose = Pose(centroid_norm=(0.6, 0.4), angle_deg=15.0, scale=1.0)
    ref = FixtureReference(cx_norm=0.5, cy_norm=0.5, angle_deg=5.0)
    t = fixture_transform(pose, ref)
    assert (t.ref_cx, t.ref_cy) == pytest.approx((0.5, 0.5))
    assert (t.live_cx, t.live_cy) == pytest.approx((0.6, 0.4))
    assert t.angle_delta_deg == pytest.approx(10.0)


def test_fixture_transform_no_rotation_correction():
    pose = Pose(centroid_norm=(0.6, 0.4), angle_deg=15.0, scale=1.0)
    ref = FixtureReference(0.5, 0.5, 5.0)
    t = fixture_transform(pose, ref, correct_rotation=False)
    assert t.angle_delta_deg == pytest.approx(0.0)


def test_transform_roi_pure_translation():
    cfg = normalize_roi_config(
        {"roi_type": "rectangle", "center_x": 0.5, "center_y": 0.5, "width": 0.2, "height": 0.2}
    )
    # Part moved +0.1 in x, -0.1 in y; no rotation.
    t = FixtureTransform(ref_cx=0.5, ref_cy=0.5, live_cx=0.6, live_cy=0.4, angle_delta_deg=0.0)
    out = transform_roi_config(cfg, t, width=100, height=100)
    assert out["center_x"] == pytest.approx(0.6)
    assert out["center_y"] == pytest.approx(0.4)
    assert out["rotation_deg"] == pytest.approx(0.0)
    # Base config untouched.
    assert cfg["center_x"] == pytest.approx(0.5)


def test_transform_roi_translation_and_rotation_square():
    # ROI centred at the reference centroid only rotates in place (delta=0 vector),
    # but its rotation_deg advances by the angle delta.
    cfg = normalize_roi_config(
        {"roi_type": "rectangle", "center_x": 0.5, "center_y": 0.5, "width": 0.2, "height": 0.2,
         "rotation_deg": 10.0}
    )
    t = FixtureTransform(ref_cx=0.5, ref_cy=0.5, live_cx=0.5, live_cy=0.5, angle_delta_deg=30.0)
    out = transform_roi_config(cfg, t, width=100, height=100)
    assert out["center_x"] == pytest.approx(0.5)
    assert out["center_y"] == pytest.approx(0.5)
    assert out["rotation_deg"] == pytest.approx(40.0)


def test_transform_roi_offset_point_rotates_about_reference():
    # A square image so normalized rotation is isotropic. ROI to the right of the
    # reference centroid, rotated +90°, should land below it.
    cfg = normalize_roi_config(
        {"roi_type": "rectangle", "center_x": 0.7, "center_y": 0.5, "width": 0.1, "height": 0.1}
    )
    t = FixtureTransform(ref_cx=0.5, ref_cy=0.5, live_cx=0.5, live_cy=0.5, angle_delta_deg=90.0)
    out = transform_roi_config(cfg, t, width=100, height=100)
    assert out["center_x"] == pytest.approx(0.5, abs=1e-6)
    assert out["center_y"] == pytest.approx(0.7, abs=1e-6)


def test_transform_roi_combined_recurses():
    cfg = normalize_roi_config(
        {
            "roi_type": "combined",
            "mode": ROI_COMBINE_INTERSECTION,
            "parts": [
                {"roi_type": "rectangle", "center_x": 0.5, "center_y": 0.5,
                 "width": 0.1, "height": 0.1},
                {"roi_type": "circle", "center_x": 0.4, "center_y": 0.4, "radius": 0.1},
            ],
        }
    )
    t = FixtureTransform(ref_cx=0.0, ref_cy=0.0, live_cx=0.1, live_cy=0.2, angle_delta_deg=0.0)
    out = transform_roi_config(cfg, t, width=100, height=100)
    assert out["parts"][0]["center_x"] == pytest.approx(0.6)
    assert out["parts"][0]["center_y"] == pytest.approx(0.7)
    assert out["parts"][1]["center_x"] == pytest.approx(0.5)
    assert out["parts"][1]["center_y"] == pytest.approx(0.6)

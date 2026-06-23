"""Tests for image-based visual axis estimation."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from dataclasses import replace

from core.object_detection import Detection
from core.tools.visual_axis import (
    principal_axis_segment_pixel,
    refine_detection_heading_from_image,
)


def _headed_diagonal_screw_scene() -> tuple[np.ndarray, Detection, tuple[float, float]]:
    """Diagonal screw with a wide head at the bottom-left and a narrow tip at the top-right."""
    image = np.full((400, 500, 3), 220, dtype=np.uint8)
    tip = (360.0, 90.0)
    head = (95.0, 305.0)
    cv2.line(image, (int(head[0]), int(head[1])), (int(tip[0]), int(tip[1])), (70, 70, 70), thickness=14)
    cv2.circle(image, (int(head[0]), int(head[1])), 42, (55, 55, 55), thickness=-1)
    cv2.rectangle(image, (55, 270), (135, 340), (50, 50, 50), thickness=-1)
    center = (227.5, 197.5)
    detection = Detection(
        cx=center[0],
        cy=center[1],
        width_px=330.0,
        height_px=280.0,
        angle_deg=180.0,
        confidence=0.9,
        class_id=0,
        class_name="screw",
        corners_px=(
            (390.0, 60.0),
            (390.0, 335.0),
            (65.0, 335.0),
            (65.0, 60.0),
        ),
    )
    return image, detection, tip


def _diagonal_screw_scene() -> tuple[np.ndarray, Detection]:
    image = np.full((400, 500, 3), 220, dtype=np.uint8)
    cv2.rectangle(image, (360, 60), (390, 340), (80, 80, 80), thickness=-1)
    detection = Detection(
        cx=250.0,
        cy=200.0,
        width_px=320.0,
        height_px=250.0,
        angle_deg=180.0,
        confidence=0.9,
        class_id=0,
        class_name="screw",
        corners_px=(
            (380.0, 330.0),
            (380.0, 70.0),
            (60.0, 70.0),
            (60.0, 330.0),
        ),
    )
    return image, detection


def test_principal_axis_segment_follows_visible_object_not_box_heading():
    image, detection = _diagonal_screw_scene()
    segment = principal_axis_segment_pixel(image, detection)
    assert segment is not None
    center, tip, tail = segment
    axis_angle = math.degrees(math.atan2(tip[1] - center[1], tip[0] - center[0]))
    assert abs(axis_angle) > 35.0
    assert abs(abs(axis_angle) - 180.0) > 20.0


def test_refine_detection_heading_caches_visual_geometry():
    image, detection = _horizontal_screw_scene()
    refined = refine_detection_heading_from_image(image, detection)
    assert refined.visual is not None
    assert refined.visual.box_corners is not None
    assert refined.visual.x_tip[0] > refined.visual.center[0]


def test_refine_detection_heading_from_image_updates_angle():
    image, detection = _diagonal_screw_scene()
    refined = refine_detection_heading_from_image(image, detection)
    assert refined.angle_deg is not None
    assert abs(refined.angle_deg - 180.0) > 20.0
    assert refined.visual is not None


def test_object_xy_axes_pixel_ignores_axis_aligned_box_on_diagonal_screw():
    from core.tools.visual_axis import object_xy_axes_pixel

    image, detection, tip = _headed_diagonal_screw_scene()
    center, _x_tail, x_tip, _y_tail, _y_tip = object_xy_axes_pixel(image, detection)
    x_angle = math.degrees(math.atan2(x_tip[1] - center[1], x_tip[0] - center[0]))
    assert abs(x_angle) > 25.0
    assert abs(x_angle) < 70.0

    to_tip = (tip[0] - center[0], tip[1] - center[1])
    tip_len = math.hypot(*to_tip)
    heading = (math.cos(math.radians(x_angle)), math.sin(math.radians(x_angle)))
    assert (heading[0] * to_tip[0] + heading[1] * to_tip[1]) / tip_len > 0.7


def test_refine_detection_heading_points_toward_narrow_tip():
    image, detection, tip = _headed_diagonal_screw_scene()
    segment = principal_axis_segment_pixel(image, detection)
    assert segment is not None
    _center, segment_tip, segment_tail = segment

    tip_distance = math.hypot(segment_tip[0] - tip[0], segment_tip[1] - tip[1])
    head = (95.0, 305.0)
    head_distance = math.hypot(segment_tip[0] - head[0], segment_tip[1] - head[1])
    assert tip_distance < head_distance

    refined = refine_detection_heading_from_image(image, detection)
    assert refined.angle_deg is not None
    heading_rad = math.radians(refined.angle_deg)
    heading_vec = (math.cos(heading_rad), math.sin(heading_rad))
    to_tip = (tip[0] - refined.cx, tip[1] - refined.cy)
    tip_len = math.hypot(*to_tip)
    alignment = (heading_vec[0] * to_tip[0] + heading_vec[1] * to_tip[1]) / tip_len
    if refined.directional:
        assert alignment > 0.85


def _horizontal_screw_scene() -> tuple[np.ndarray, Detection]:
    """Horizontal screw with head on the left and tip on the right."""
    image = np.full((300, 500, 3), 220, dtype=np.uint8)
    head = (70.0, 150.0)
    tip = (430.0, 150.0)
    cv2.line(
        image,
        (int(head[0]), int(head[1])),
        (int(tip[0]), int(tip[1])),
        (70, 70, 70),
        thickness=14,
    )
    cv2.circle(image, (int(head[0]), int(head[1])), 36, (55, 55, 55), thickness=-1)
    detection = Detection(
        cx=250.0,
        cy=150.0,
        width_px=380.0,
        height_px=90.0,
        angle_deg=0.0,
        directional=True,
        confidence=0.9,
        class_id=0,
        class_name="screw",
    )
    return image, detection


def test_object_xy_axes_pixel_aligns_with_horizontal_screw():
    from core.tools.visual_axis import object_xy_axes_pixel

    image, detection = _horizontal_screw_scene()
    center, _x_tail, x_tip, _y_tail, _y_tip = object_xy_axes_pixel(image, detection)
    x_angle = math.degrees(math.atan2(x_tip[1] - center[1], x_tip[0] - center[0]))
    assert abs(x_angle) < 8.0
    assert x_tip[0] > center[0]


def test_object_xy_axes_pixel_ignores_wrong_directional_heading_sign():
    """Image head/tail cues win over a flipped model heading."""
    from core.tools.visual_axis import object_xy_axes_pixel

    image, detection, tip = _headed_diagonal_screw_scene()
    wrong_heading = replace(detection, directional=True, angle_deg=135.0)
    center, _x_tail, x_tip, _y_tail, _y_tip = object_xy_axes_pixel(image, wrong_heading)
    to_tip = (tip[0] - center[0], tip[1] - center[1])
    tip_len = math.hypot(*to_tip)
    x_vec = (x_tip[0] - center[0], x_tip[1] - center[1])
    x_len = math.hypot(*x_vec)
    alignment = (x_vec[0] * to_tip[0] + x_vec[1] * to_tip[1]) / (tip_len * x_len)
    assert alignment > 0.85


def test_object_xy_axes_pixel_horizontal_ignores_flipped_model_heading():
    from core.tools.visual_axis import object_xy_axes_pixel

    image, detection = _horizontal_screw_scene()
    wrong_heading = replace(detection, directional=True, angle_deg=180.0)
    center, _x_tail, x_tip, _y_tail, _y_tip = object_xy_axes_pixel(image, wrong_heading)
    assert x_tip[0] > center[0]


def _headed_tl_br_screw_scene() -> tuple[np.ndarray, Detection, tuple[float, float]]:
    """Head at top-left, tip at bottom-right (common failure orientation)."""
    image = np.full((400, 500, 3), 220, dtype=np.uint8)
    head = (95.0, 95.0)
    tip = (380.0, 320.0)
    cv2.line(
        image,
        (int(head[0]), int(head[1])),
        (int(tip[0]), int(tip[1])),
        (70, 70, 70),
        thickness=14,
    )
    cv2.circle(image, (int(head[0]), int(head[1])), 42, (55, 55, 55), thickness=-1)
    cv2.rectangle(image, (55, 60), (135, 130), (50, 50, 50), thickness=-1)
    center = (237.5, 207.5)
    detection = Detection(
        cx=center[0],
        cy=center[1],
        width_px=330.0,
        height_px=280.0,
        angle_deg=45.0,
        confidence=0.9,
        class_id=0,
        class_name="screw",
    )
    return image, detection, tip


def test_object_xy_axes_pixel_head_top_left_tip_bottom_right():
    from core.tools.visual_axis import object_xy_axes_pixel

    image, detection, tip = _headed_tl_br_screw_scene()
    center, _x_tail, x_tip, _y_tail, _y_tip = object_xy_axes_pixel(image, detection)
    to_tip = (tip[0] - center[0], tip[1] - center[1])
    tip_len = math.hypot(*to_tip)
    x_vec = (x_tip[0] - center[0], x_tip[1] - center[1])
    x_len = math.hypot(*x_vec)
    alignment = (x_vec[0] * to_tip[0] + x_vec[1] * to_tip[1]) / (tip_len * x_len)
    assert alignment > 0.85

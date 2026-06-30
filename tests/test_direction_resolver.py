"""Tests for OBB directional flip-resolver (synthetic geometry, no model)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from core.tools.detection_types import Detection, format_detection_rows
from core.tools.direction_resolver import (
    WidthHeuristicResolver,
    apply_direction,
    normalize_directional_angle_deg,
)


def _obb_detection(
    *,
    cx: float,
    cy: float,
    width_px: float,
    height_px: float,
    angle_deg: float,
    directional: bool = False,
) -> Detection:
    return Detection(
        cx=cx,
        cy=cy,
        width_px=width_px,
        height_px=height_px,
        angle_deg=angle_deg,
        confidence=0.9,
        class_id=0,
        class_name="part",
        directional=directional,
    )


def _wide_left_part_image() -> np.ndarray:
    """Horizontal part: wider at the left end, narrower at the right (head on left)."""
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(image, (35, 60), (95, 140), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (95, 80), (165, 120), (255, 255, 255), thickness=-1)
    return image


def _wide_right_part_image() -> np.ndarray:
    """Horizontal part: narrower at the left end, wider at the right (head on right)."""
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(image, (35, 80), (105, 120), (255, 255, 255), thickness=-1)
    cv2.rectangle(image, (105, 60), (165, 140), (255, 255, 255), thickness=-1)
    return image


def _uniform_bar_image() -> np.ndarray:
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(image, (40, 85), (160, 115), (255, 255, 255), thickness=-1)
    return image


def test_width_heuristic_resolver_points_from_wide_end_to_narrow_end():
    image = _wide_left_part_image()
    detection = _obb_detection(cx=100.0, cy=100.0, width_px=130.0, height_px=80.0, angle_deg=0.0)
    resolver = WidthHeuristicResolver()

    angle = resolver.resolve(image, detection)

    assert angle is not None
    assert 0.0 <= angle < 360.0
    assert angle == pytest.approx(0.0, abs=25.0)


def test_width_heuristic_resolver_points_from_wide_right_end_flips_heading():
    """Wide end on the +x side → heading flips by 180° (head -> tip points to -x)."""
    image = _wide_right_part_image()
    detection = _obb_detection(cx=100.0, cy=100.0, width_px=130.0, height_px=80.0, angle_deg=0.0)
    resolver = WidthHeuristicResolver()

    angle = resolver.resolve(image, detection)

    assert angle is not None
    assert 0.0 <= angle < 360.0
    # Opposite end from _wide_left_part_image: this must resolve near 180°, not 0°.
    assert angle == pytest.approx(180.0, abs=25.0)


def test_width_heuristic_resolver_honors_custom_mask_fn_seam():
    """The mask_fn seam is the documented extension point; a custom mask drives the result."""
    image = _wide_right_part_image()
    detection = _obb_detection(cx=100.0, cy=100.0, width_px=130.0, height_px=80.0, angle_deg=0.0)
    calls: list[tuple[int, int]] = []

    def tracking_mask(gray: np.ndarray) -> np.ndarray:
        calls.append(gray.shape[:2])
        # Reuse the default segmentation; assert only that the seam is invoked.
        from core.tools.direction_resolver import foreground_mask_from_gray

        return foreground_mask_from_gray(gray)

    resolver = WidthHeuristicResolver(mask_fn=tracking_mask)
    angle = resolver.resolve(image, detection)

    assert calls, "custom mask_fn was never called — seam not wired"
    assert angle == pytest.approx(180.0, abs=25.0)


def test_width_heuristic_resolver_returns_none_for_symmetric_part():
    image = _uniform_bar_image()
    detection = _obb_detection(cx=100.0, cy=100.0, width_px=120.0, height_px=30.0, angle_deg=0.0)
    resolver = WidthHeuristicResolver()

    assert resolver.resolve(image, detection) is None


def test_apply_direction_promotes_only_resolved_detections():
    image = _wide_left_part_image()
    axis_detection = _obb_detection(
        cx=100.0,
        cy=100.0,
        width_px=130.0,
        height_px=80.0,
        angle_deg=0.0,
    )
    symmetric = _obb_detection(
        cx=100.0,
        cy=100.0,
        width_px=120.0,
        height_px=30.0,
        angle_deg=0.0,
    )
    detect_row = Detection(
        cx=10.0,
        cy=10.0,
        width_px=20.0,
        height_px=20.0,
        angle_deg=None,
        confidence=0.5,
        class_id=0,
        class_name="screw",
    )

    promoted = apply_direction(
        image,
        [axis_detection, symmetric, detect_row],
        WidthHeuristicResolver(),
    )

    assert promoted[0].directional is True
    assert promoted[0].angle_deg is not None
    assert 0.0 <= promoted[0].angle_deg < 360.0
    assert promoted[1].directional is False
    assert promoted[1].angle_deg == pytest.approx(0.0)
    assert promoted[2] is detect_row
    assert promoted[2].angle_deg is None


def test_apply_direction_uses_frozen_dataclass_replace():
    detection = _obb_detection(cx=50.0, cy=50.0, width_px=40.0, height_px=20.0, angle_deg=45.0)
    resolver = MagicMock()
    resolver.resolve.return_value = 225.0
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    promoted = apply_direction(image, [detection], resolver)[0]

    assert promoted is not detection
    assert promoted.angle_deg == pytest.approx(225.0)
    assert promoted.directional is True
    assert detection.angle_deg == pytest.approx(45.0)
    assert detection.directional is False
    with pytest.raises(FrozenInstanceError):
        promoted.angle_deg = 10.0  # type: ignore[misc]


def test_apply_direction_leaves_detect_path_rows_untouched():
    detect_row = Detection(
        cx=1.0,
        cy=2.0,
        width_px=3.0,
        height_px=4.0,
        angle_deg=None,
        confidence=0.8,
        class_id=1,
        class_name="nut",
    )
    resolver = MagicMock()
    resolver.resolve.return_value = 90.0

    result = apply_direction(np.zeros((20, 20, 3), dtype=np.uint8), [detect_row], resolver)

    assert result[0] is detect_row
    resolver.resolve.assert_not_called()


def test_format_detection_rows_marks_axis_and_directional_angles():
    text = format_detection_rows(
        [
            Detection(
                cx=1.0,
                cy=2.0,
                width_px=10.0,
                height_px=10.0,
                angle_deg=None,
                confidence=0.9,
                class_id=0,
                class_name="screw",
            ),
            Detection(
                cx=3.0,
                cy=4.0,
                width_px=20.0,
                height_px=10.0,
                angle_deg=47.0,
                confidence=0.8,
                class_id=1,
                class_name="part",
            ),
            Detection(
                cx=5.0,
                cy=6.0,
                width_px=20.0,
                height_px=10.0,
                angle_deg=227.0,
                confidence=0.7,
                class_id=2,
                class_name="part",
                directional=True,
            ),
        ]
    )
    assert "—°" in text
    assert "47.0°" in text
    assert "227.0°" in text


def test_normalize_directional_angle_deg_wraps_to_zero_three_sixty():
    assert normalize_directional_angle_deg(360.0) == pytest.approx(0.0)
    assert normalize_directional_angle_deg(-90.0) == pytest.approx(270.0)

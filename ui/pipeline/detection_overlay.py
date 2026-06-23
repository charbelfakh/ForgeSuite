"""Object-detection overlay helpers for the pipeline result panel."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from core.object_detection import Detection
from core.tools.visual_axis import (
    object_oriented_box_corners_pixel,
    object_xy_axes_pixel,
    principal_axis_segment_pixel,
)
from ui.pipeline.display_mapping import (
    detection_axis_from_corners_display,
    detection_box_corners_display,
    detection_xy_axes_pixel,
    pixel_point_to_display,
)

DetectionXYAxesDisplay = tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]


def infer_background_size(
    detections: Sequence[Detection],
    *,
    min_size: int = 200,
) -> tuple[int, int]:
    """Choose a background aspect ratio from detection extents, or square when empty."""
    if not detections:
        return (min_size, min_size)
    max_x = max(item.cx + item.width_px / 2.0 for item in detections)
    max_y = max(item.cy + item.height_px / 2.0 for item in detections)
    width = max(int(round(max_x)), min_size)
    height = max(int(round(max_y)), min_size)
    return (width, height)


def neutral_background_for_detections(
    detections: Sequence[Detection],
    *,
    min_size: int = 200,
) -> np.ndarray:
    """Dark neutral BGR canvas sized to detection layout when no source image is available."""
    width, height = infer_background_size(detections, min_size=min_size)
    return np.full((height, width, 3), 48, dtype=np.uint8)


def detection_visual_axis_display(
    image_bgr: np.ndarray | None,
    detection: Detection,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """
    Return display-space ``(center, tip, tail)`` aligned to the visible object axis.

    Falls back to the model box axis when foreground analysis is unavailable.
    """
    if image_bgr is not None and image_bgr.size > 0:
        segment = principal_axis_segment_pixel(image_bgr, detection)
        if segment is not None:
            center_px, tip_px, tail_px = segment
            return (
                pixel_point_to_display(
                    center_px[0],
                    center_px[1],
                    image_width,
                    image_height,
                    content_rect,
                ),
                pixel_point_to_display(
                    tip_px[0],
                    tip_px[1],
                    image_width,
                    image_height,
                    content_rect,
                ),
                pixel_point_to_display(
                    tail_px[0],
                    tail_px[1],
                    image_width,
                    image_height,
                    content_rect,
                ),
            )

    corners = detection_box_corners_display(
        detection.cx,
        detection.cy,
        detection.width_px,
        detection.height_px,
        detection.angle_deg,
        image_width,
        image_height,
        content_rect,
        corners_px=detection.corners_px,
    )
    return detection_axis_from_corners_display(corners, detection.angle_deg)


def _xy_axes_pixel(
    image_bgr: np.ndarray | None,
    detection: Detection,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Return ``(center, x_tail, x_tip, y_tail, y_tip)`` in image pixel space."""
    if detection.visual is not None:
        geometry = detection.visual
        return (
            geometry.center,
            geometry.x_tail,
            geometry.x_tip,
            geometry.y_tail,
            geometry.y_tip,
        )

    if image_bgr is not None and image_bgr.size > 0:
        axes = object_xy_axes_pixel(image_bgr, detection)
        if axes is not None:
            return axes

    return detection_xy_axes_pixel(
        detection.cx,
        detection.cy,
        detection.width_px,
        detection.height_px,
        detection.angle_deg,
        corners_px=detection.corners_px,
    )


def object_box_corners_display(
    image_bgr: np.ndarray | None,
    detection: Detection,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Return display corners fitted to the visible object, else the model box."""
    if image_bgr is not None and image_bgr.size > 0:
        corners_px = object_oriented_box_corners_pixel(image_bgr, detection)
        if corners_px is not None:
            return [
                pixel_point_to_display(
                    point[0],
                    point[1],
                    image_width,
                    image_height,
                    content_rect,
                )
                for point in corners_px
            ]

    long_px = max(float(detection.width_px), float(detection.height_px))
    short_px = min(float(detection.width_px), float(detection.height_px))
    return detection_box_corners_display(
        detection.cx,
        detection.cy,
        long_px,
        short_px,
        detection.angle_deg,
        image_width,
        image_height,
        content_rect,
        corners_px=detection.corners_px if detection.angle_deg is None else None,
    )


def detection_xy_axes_display(
    image_bgr: np.ndarray | None,
    detection: Detection,
    image_width: int,
    image_height: int,
    content_rect: tuple[float, float, float, float],
) -> DetectionXYAxesDisplay:
    """
    Return display-space ``(center, x_tail, x_tip, y_tail, y_tip)``.

    ``+X`` follows the resolved long axis (or image right when no angle is available).
    ``+Y`` is perpendicular in image coordinates (y increases downward).
    """
    center_px, x_tail_px, x_tip_px, y_tail_px, y_tip_px = _xy_axes_pixel(image_bgr, detection)

    def to_display(point: tuple[float, float]) -> tuple[float, float]:
        return pixel_point_to_display(
            point[0],
            point[1],
            image_width,
            image_height,
            content_rect,
        )

    return (
        to_display(center_px),
        to_display(x_tail_px),
        to_display(x_tip_px),
        to_display(y_tail_px),
        to_display(y_tip_px),
    )

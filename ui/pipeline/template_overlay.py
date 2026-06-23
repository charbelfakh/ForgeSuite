"""Template-match overlay helpers for the pipeline result panel."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.template_matching import Match


def infer_background_size(
    matches: Sequence[Match],
    *,
    min_size: int = 200,
) -> tuple[int, int]:
    """Choose a background aspect ratio from match extents, or square when empty."""
    if not matches:
        return (min_size, min_size)
    max_x = max(match.bbox_norm[0] + match.bbox_norm[2] for match in matches)
    max_y = max(match.bbox_norm[1] + match.bbox_norm[3] for match in matches)
    width = max(int(round(max_x * 1000)), min_size)
    height = max(int(round(max_y * 1000)), min_size)
    return (width, height)


def neutral_background_for_matches(
    matches: Sequence[Match],
    *,
    min_size: int = 200,
) -> np.ndarray:
    """Dark neutral BGR canvas sized to match layout when no source image is available."""
    width, height = infer_background_size(matches, min_size=min_size)
    return np.full((height, width, 3), 48, dtype=np.uint8)


def match_display_quad_norm(match: Match) -> list[tuple[float, float]]:
    """
    Rotated quad in normalized image coordinates for overlay drawing.

    Reconstructs a pose-aligned rectangle from homography-derived match fields
    (centroid, axis-aligned bbox size, rotation).
    """
    centroid_x, centroid_y = match.centroid_norm
    width_norm, height_norm = match.bbox_norm[2], match.bbox_norm[3]
    half_w = width_norm * 0.5
    half_h = height_norm * 0.5
    angle = math.radians(match.angle_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    local_corners = (
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    )
    quad: list[tuple[float, float]] = []
    for local_x, local_y in local_corners:
        quad.append(
            (
                centroid_x + local_x * cos_a - local_y * sin_a,
                centroid_y + local_x * sin_a + local_y * cos_a,
            )
        )
    return quad

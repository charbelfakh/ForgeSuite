"""Direction resolution for OBB detections (Qt-free, swappable post-processing)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from core.tools.detection_types import Detection

# Fraction of half-length from box center — inset from the tip to avoid edge noise.
DEFAULT_SAMPLE_POS = 0.65
# Band thickness along the long axis — wide enough to average local width, narrow enough to stay near one end.
DEFAULT_BAND_WIDTH_FRAC = 0.18
# Relative difference below which the two ends are treated as ambiguous (do not guess).
DEFAULT_AMBIGUITY_TOLERANCE = 0.10

ForegroundMaskFn = Callable[[np.ndarray], np.ndarray]

__all__ = [
    "DEFAULT_AMBIGUITY_TOLERANCE",
    "DEFAULT_BAND_WIDTH_FRAC",
    "DEFAULT_SAMPLE_POS",
    "DirectionResolver",
    "WidthHeuristicResolver",
    "apply_direction",
    "foreground_mask_from_gray",
    "normalize_directional_angle_deg",
]


def axis_angle_deg(angle_deg: float) -> float:
    """Reduce a heading in [0, 360) to the box-drawing axis angle in [0, 180)."""
    degrees = float(angle_deg) % 180.0
    if degrees < 0.0:
        degrees += 180.0
    return degrees


class DirectionResolver(Protocol):
    """Promote an OBB detection to a directional heading."""

    def resolve(self, image_bgr: np.ndarray, detection: Detection) -> float | None:
        """
        Return a directional heading in [0, 360) degrees, or None when undecidable.

        *detection.angle_deg* is the model heading in [0, 360) on input.
        """


def normalize_directional_angle_deg(angle_deg: float) -> float:
    """Normalize an angle to [0, 360) degrees."""
    value = float(angle_deg) % 360.0
    if value < 0.0:
        value += 360.0
    return value


def foreground_mask_from_gray(gray: np.ndarray) -> np.ndarray:
    """Binary foreground mask via Otsu thresholding (swappable segmentation entry point)."""
    if gray.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def _long_short_halves(detection: Detection) -> tuple[float, float]:
    half_long = max(float(detection.width_px), float(detection.height_px)) / 2.0
    half_short = min(float(detection.width_px), float(detection.height_px)) / 2.0
    return half_long, half_short


def _aligned_box_gray(
    image_bgr: np.ndarray,
    detection: Detection,
    *,
    padding: float = 1.25,
) -> tuple[np.ndarray, float, float, float, float]:
    """
    Rotate *image_bgr* so the box long axis is horizontal and return a tight gray crop.

    Returns (gray_crop, half_long, half_short, local_cx, local_cy).
    """
    axis_deg = axis_angle_deg(float(detection.angle_deg or 0.0))
    cx = float(detection.cx)
    cy = float(detection.cy)
    half_long, half_short = _long_short_halves(detection)
    pad_long = half_long * padding
    pad_short = half_short * padding

    height, width = image_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((cx, cy), axis_deg, 1.0)
    rotated = cv2.warpAffine(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    x0 = max(0, int(math.floor(cx - pad_long)))
    x1 = min(width, int(math.ceil(cx + pad_long)))
    y0 = max(0, int(math.floor(cy - pad_short)))
    y1 = min(height, int(math.ceil(cy + pad_short)))
    crop_bgr = rotated[y0:y1, x0:x1]
    if crop_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8), half_long, half_short, 0.0, 0.0

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return gray, half_long, half_short, cx - x0, cy - y0


def _perpendicular_extent_in_band(
    foreground: np.ndarray,
    *,
    sample_x: float,
    band_width: float,
    local_cy: float,
    half_short: float,
) -> float:
    """Measure foreground span perpendicular to the long axis inside one end band."""
    if foreground.size == 0:
        return 0.0

    height, width = foreground.shape[:2]
    x0 = max(0, int(math.floor(sample_x - band_width / 2.0)))
    x1 = min(width, int(math.ceil(sample_x + band_width / 2.0)))
    y_margin = max(half_short * 1.25, 2.0)
    y0 = max(0, int(math.floor(local_cy - y_margin)))
    y1 = min(height, int(math.ceil(local_cy + y_margin)))
    if x0 >= x1 or y0 >= y1:
        return 0.0

    region = foreground[y0:y1, x0:x1] > 0
    if not region.any():
        return 0.0

    rows = np.where(region.any(axis=1))[0]
    return float(rows.max() - rows.min() + 1)


@dataclass(frozen=True)
class WidthHeuristicResolver:
    """
    Head = wider end (perpendicular extent); direction points head -> tip (narrower end).
    """

    sample_pos: float = DEFAULT_SAMPLE_POS
    band_width_frac: float = DEFAULT_BAND_WIDTH_FRAC
    ambiguity_tolerance: float = DEFAULT_AMBIGUITY_TOLERANCE
    mask_fn: ForegroundMaskFn = foreground_mask_from_gray

    def resolve(self, image_bgr: np.ndarray, detection: Detection) -> float | None:
        if detection.angle_deg is None:
            return None
        if image_bgr is None or image_bgr.size == 0:
            return None

        half_long, half_short = _long_short_halves(detection)
        if half_long <= 0.0 or half_short <= 0.0:
            return None

        gray, half_long, half_short, local_cx, local_cy = _aligned_box_gray(
            image_bgr,
            detection,
        )
        foreground = self.mask_fn(gray)
        band_width = max(self.band_width_frac * half_long, 2.0)
        sample_offset = self.sample_pos * half_long

        width_positive_end = _perpendicular_extent_in_band(
            foreground,
            sample_x=local_cx + sample_offset,
            band_width=band_width,
            local_cy=local_cy,
            half_short=half_short,
        )
        width_negative_end = _perpendicular_extent_in_band(
            foreground,
            sample_x=local_cx - sample_offset,
            band_width=band_width,
            local_cy=local_cy,
            half_short=half_short,
        )

        if width_positive_end <= 0.0 and width_negative_end <= 0.0:
            return None

        max_width = max(width_positive_end, width_negative_end)
        min_width = min(width_positive_end, width_negative_end)
        if max_width <= 0.0:
            return None
        if (max_width - min_width) / max_width < self.ambiguity_tolerance:
            return None

        axis_deg = axis_angle_deg(float(detection.angle_deg))
        # Positive local +x aligns with axis_deg; head at wider end, tip at the opposite end.
        if width_positive_end > width_negative_end:
            return normalize_directional_angle_deg(axis_deg + 180.0)
        return normalize_directional_angle_deg(axis_deg)


def apply_direction(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    resolver: DirectionResolver,
) -> list[Detection]:
    """
    Return new detections with headings in [0, 360) where direction is resolved.

    Unresolved OBB rows keep the model heading in [0, 360) and ``directional=False``.
    Detect-path rows (``angle_deg is None``) are returned unchanged.
    """
    promoted: list[Detection] = []
    for detection in detections:
        if detection.angle_deg is None:
            promoted.append(detection)
            continue
        directional_angle = resolver.resolve(image_bgr, detection)
        if directional_angle is None:
            promoted.append(detection)
            continue
        promoted.append(
            replace(
                detection,
                angle_deg=directional_angle,
                directional=True,
                corners_px=detection.corners_px,
            )
        )
    return promoted

"""Qt-free HSV color segmentation / presence checks (OpenCV).

Enables color-based inspection (presence, fill, label/cap verification) that the
grayscale tools can't do. ``color_mask`` produces a binary mask; ``color_fraction``
reports the share of an image matching a color band for a Threshold/Tolerance verdict.
"""

from __future__ import annotations

import cv2
import numpy as np

# OpenCV HSV ranges: H 0-179, S 0-255, V 0-255.
HSV_MAX = (179, 255, 255)


def color_mask(
    bgr: np.ndarray,
    *,
    h_low: int, s_low: int, v_low: int,
    h_high: int, s_high: int, v_high: int,
) -> np.ndarray:
    """Return a uint8 mask (0/255) of pixels inside the HSV band.

    Supports a wrap-around hue range (``h_low > h_high``) by combining two bands,
    so reds straddling 0/179 work.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_lo, v_lo = int(s_low), int(v_low)
    s_hi, v_hi = int(s_high), int(v_high)
    if int(h_low) <= int(h_high):
        lower = np.array([int(h_low), s_lo, v_lo], dtype=np.uint8)
        upper = np.array([int(h_high), s_hi, v_hi], dtype=np.uint8)
        return cv2.inRange(hsv, lower, upper)
    # Hue wraps past 179 → union of [h_low,179] and [0,h_high].
    lower1 = np.array([int(h_low), s_lo, v_lo], dtype=np.uint8)
    upper1 = np.array([179, s_hi, v_hi], dtype=np.uint8)
    lower2 = np.array([0, s_lo, v_lo], dtype=np.uint8)
    upper2 = np.array([int(h_high), s_hi, v_hi], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, lower1, upper1), cv2.inRange(hsv, lower2, upper2))


def color_fraction(mask: np.ndarray) -> float:
    """Fraction (0..1) of mask pixels that are set."""
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    """Promote a single-channel mask to a 3-channel BGR image for chaining/display."""
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def hsv_band_from_region(
    bgr: np.ndarray,
    rect_norm: tuple[float, float, float, float],
    *,
    h_margin: int = 10,
    s_margin: int = 40,
    v_margin: int = 40,
    percentile: float = 2.0,
) -> dict[str, int]:
    """Derive an HSV threshold band from a sampled image region (eyedropper).

    Uses robust percentiles (default 2nd–98th) of the cropped region per channel,
    padded by per-channel margins and clamped to valid OpenCV HSV ranges. Returns a
    dict of ``{h_low,s_low,v_low,h_high,s_high,v_high}`` ready for node config.
    """
    h, w = bgr.shape[:2]
    x, y, rw, rh = rect_norm
    x0 = max(0, min(w - 1, int(round(x * w))))
    y0 = max(0, min(h - 1, int(round(y * h))))
    x1 = max(x0 + 1, min(w, int(round((x + rw) * w))))
    y1 = max(y0 + 1, min(h, int(round((y + rh) * h))))
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return {"h_low": 0, "s_low": 0, "v_low": 0, "h_high": 179, "s_high": 255, "v_high": 255}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lo_p, hi_p = float(percentile), 100.0 - float(percentile)
    h_lo, h_hi = np.percentile(hsv[:, 0], [lo_p, hi_p])
    s_lo, s_hi = np.percentile(hsv[:, 1], [lo_p, hi_p])
    v_lo, v_hi = np.percentile(hsv[:, 2], [lo_p, hi_p])

    def _clamp(value: float, hi: int) -> int:
        return int(max(0, min(hi, round(value))))

    return {
        "h_low": _clamp(h_lo - h_margin, 179),
        "h_high": _clamp(h_hi + h_margin, 179),
        "s_low": _clamp(s_lo - s_margin, 255),
        "s_high": _clamp(s_hi + s_margin, 255),
        "v_low": _clamp(v_lo - v_margin, 255),
        "v_high": _clamp(v_hi + v_margin, 255),
    }

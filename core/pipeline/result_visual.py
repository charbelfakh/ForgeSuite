"""Helpers for rendering pipeline results (Qt-free)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core import NormRect
from core.roi import bgr_with_roi_overlay as _bgr_with_roi_config_overlay


def bgr_with_roi_overlay(bgr: np.ndarray, roi: NormRect | dict[str, Any]) -> np.ndarray:
    """Draw a normalized ROI on a copy of the source image."""
    if isinstance(roi, NormRect):
        out = np.array(bgr, copy=True)
        height, width = out.shape[:2]
        x1 = int(round(roi.x * width))
        y1 = int(round(roi.y * height))
        x2 = int(round((roi.x + roi.width) * width))
        y2 = int(round((roi.y + roi.height) * height))
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), max(2, min(height, width) // 200 or 2))
        return out
    return _bgr_with_roi_config_overlay(bgr, roi)

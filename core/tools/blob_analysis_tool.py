"""Blob Analysis tool adapter — no weights or manifest presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.blob_analysis import BlobInfo, detect_blobs
from core.tools.base import ToolLoadContext


@dataclass
class BlobAnalysisLoadedTool:
    """Stateless blob detector exposed through the LoadedTool infer hook."""

    image_size: int = 0
    default_threshold: Optional[float] = None
    threshold_mode: str = "binary"
    threshold_value: float = 127.0
    connectivity: int = 8
    min_area: int = 1
    max_area: int = 10_000_000

    def detect(self, bgr: np.ndarray) -> list[BlobInfo]:
        return detect_blobs(
            bgr,
            threshold_mode=self.threshold_mode,
            threshold_value=self.threshold_value,
            connectivity=self.connectivity,
            min_area=self.min_area,
            max_area=self.max_area,
        )

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        """Return blob count as score and a label mask for visualization."""
        blobs = self.detect(roi_bgr)
        gray = (
            cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            if roi_bgr.ndim == 3
            else roi_bgr
        )
        mask = np.zeros_like(gray, dtype=np.float32)
        height, width = gray.shape[:2]
        for blob in blobs:
            x, y, bw, bh = blob.bbox_norm
            x0 = max(0, int(round(x * width)))
            y0 = max(0, int(round(y * height)))
            x1 = min(width, int(round((x + bw) * width)))
            y1 = min(height, int(round((y + bh) * height)))
            mask[y0:y1, x0:x1] = 1.0
        return float(len(blobs)), mask


class BlobAnalysisTool:
    name = "BlobAnalysis"

    def list_presets(self) -> list[str]:
        return []

    def load(self, ctx: ToolLoadContext) -> BlobAnalysisLoadedTool:
        del ctx
        return BlobAnalysisLoadedTool()

"""Synthetic inspection tool (no model weights)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.tools.base import ToolLoadContext


def run_dummy(roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dev = np.abs(gray - gray.mean())
    heatmap = dev / (dev.max() + 1e-6)
    score = float((heatmap > 0.5).mean())
    return score, heatmap


@dataclass
class DummyLoadedTool:
    image_size: int = 256
    default_threshold: Optional[float] = 0.5

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        return run_dummy(roi_bgr)


class DummyTool:
    name = "Dummy"

    def list_presets(self) -> list[str]:
        return ["default"]

    def load(self, ctx: ToolLoadContext) -> DummyLoadedTool:
        del ctx
        return DummyLoadedTool()

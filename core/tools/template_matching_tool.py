"""Template Matching tool adapter — artifact prepared at load time, not each infer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.template_matching import (
    Match,
    TemplateArtifact,
    embed_template_in_config,
    match,
    orb_params_from_config,
    prepare_template,
    resolve_template_bgr,
)
from core.tools.base import ToolLoadContext


@dataclass
class TemplateMatchingLoadedTool:
    """Template matcher with a cached feature artifact."""

    artifact: TemplateArtifact
    ratio_threshold: float = 0.75
    min_inliers: int = 4
    max_matches: int = 10
    image_size: int = 0
    default_threshold: float | None = None

    def find_matches(self, scene_bgr: np.ndarray) -> list[Match]:
        return match(
            scene_bgr,
            self.artifact,
            ratio_threshold=self.ratio_threshold,
            min_inliers=self.min_inliers,
            max_matches=self.max_matches,
        )

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        """Return match count as score and a bbox mask for visualization."""
        matches = self.find_matches(roi_bgr)
        gray = (
            cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            if roi_bgr.ndim == 3
            else roi_bgr
        )
        mask = np.zeros(gray.shape, dtype=np.float32)
        height, width = gray.shape[:2]
        for item in matches:
            x, y, bw, bh = item.bbox_norm
            x0 = max(0, int(round(x * width)))
            y0 = max(0, int(round(y * height)))
            x1 = min(width, int(round((x + bw) * width)))
            y1 = min(height, int(round((y + bh) * height)))
            mask[y0:y1, x0:x1] = 1.0
        return float(len(matches)), mask


class TemplateMatchingTool:
    """Non-trainable template matcher configured per pipeline node."""

    name = "TemplateMatching"

    def list_presets(self) -> list[str]:
        return []

    def load(self, ctx: ToolLoadContext) -> TemplateMatchingLoadedTool:
        if not ctx.config:
            raise ValueError(
                "TemplateMatching requires ToolLoadContext.config with template settings."
            )
        return self._load_from_config(ctx.config)

    def _load_from_config(self, config: dict[str, Any]) -> TemplateMatchingLoadedTool:
        """Prepare and cache the template artifact once for repeated inference."""
        merged = embed_template_in_config(config)
        template_bgr = resolve_template_bgr(merged)
        detector = str(merged.get("detector", "orb"))
        orb_params = orb_params_from_config(merged) if detector == "orb" else None
        artifact = prepare_template(
            template_bgr,
            detector=detector,
            orb_params=orb_params,
        )
        return TemplateMatchingLoadedTool(
            artifact=artifact,
            ratio_threshold=float(merged.get("ratio_threshold", 0.75)),
            min_inliers=int(merged.get("min_inliers", 4)),
            max_matches=int(merged.get("max_matches", 10)),
            image_size=max(template_bgr.shape[:2]),
        )

"""Qt-free inspection core for ForgeStation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import cv2
import logging
import numpy as np

from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.registry import get_tool

USE_DUMMY = False

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NormRect:
    x: float
    y: float
    width: float
    height: float


@dataclass
class RoiResult:
    roi_index: int
    score: float
    passed: bool
    heatmap: Optional[np.ndarray] = None


@dataclass
class ImageResult:
    path: str
    worst_score: float
    passed: bool
    roi_results: list[RoiResult]


@dataclass
class BatchRunResult:
    results: list[ImageResult]
    cancelled: bool
    skipped_count: int


def verdict_passed(score: float, threshold: float) -> bool:
    """True when score is below threshold (PASS)."""
    return score < threshold


def measurement_in_tolerance(value: float, nominal: float, tolerance: float) -> bool:
    """True when value is within [nominal - tolerance, nominal + tolerance]."""
    return (nominal - tolerance) <= value <= (nominal + tolerance)


def migrate_job(job: dict) -> dict:
    """Upgrade legacy category/method job files to tool/preset schema."""
    if "tool" in job and "preset" in job:
        return job
    category = job.get("category")
    method = job.get("method")
    if category and method:
        migrated = dict(job)
        migrated["tool"] = "AnomalyDetection"
        migrated["preset"] = f"{category}::{method}"
        return migrated
    return job


def normalize_map(amap: np.ndarray) -> np.ndarray:
    """Robust 1st-99th percentile scaling to [0,1] for display (not the verdict)."""
    amap = amap.astype(np.float32)
    lo, hi = np.percentile(amap, 1), np.percentile(amap, 99)
    if hi - lo < 1e-9:
        return np.zeros_like(amap)
    return np.clip((amap - lo) / (hi - lo), 0.0, 1.0)


def crop_norm(bgr: np.ndarray, rect_norm: NormRect) -> Optional[np.ndarray]:
    """Crop an image using a normalized [0,1] rectangle. None if too small."""
    h, w = bgr.shape[:2]
    x = int(round(rect_norm.x * w))
    y = int(round(rect_norm.y * h))
    rw = int(round(rect_norm.width * w))
    rh = int(round(rect_norm.height * h))
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    rw = max(0, min(w - x, rw))
    rh = max(0, min(h - y, rh))
    if rw < 5 or rh < 5:
        return None
    return bgr[y : y + rh, x : x + rw].copy()


def _resolve_tool(
    tool: Optional[LoadedTool],
    *,
    use_dummy: bool = USE_DUMMY,
) -> LoadedTool:
    if use_dummy:
        return get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    if tool is None:
        raise ValueError("tool required when use_dummy is False")
    return tool


def infer_roi(
    tool: Optional[LoadedTool],
    roi_bgr: np.ndarray,
    *,
    use_dummy: bool = USE_DUMMY,
) -> tuple[float, np.ndarray]:
    return _resolve_tool(tool, use_dummy=use_dummy).infer(roi_bgr)


def inspect_rois(
    tool: Optional[LoadedTool],
    bgr: np.ndarray,
    rois_norm: list[NormRect],
    threshold: float,
    *,
    use_dummy: bool = USE_DUMMY,
) -> list[RoiResult]:
    resolved = _resolve_tool(tool, use_dummy=use_dummy)
    results: list[RoiResult] = []
    for i, roi in enumerate(rois_norm):
        crop = crop_norm(bgr, roi)
        if crop is None:
            continue
        score, amap = resolved.infer(crop)
        results.append(
            RoiResult(
                roi_index=i,
                score=score,
                passed=verdict_passed(score, threshold),
                heatmap=normalize_map(amap),
            )
        )
    return results


def inspect_image_batch(
    tool: Optional[LoadedTool],
    path: str,
    rois_norm: list[NormRect],
    threshold: float,
    *,
    use_dummy: bool = USE_DUMMY,
) -> ImageResult:
    bgr = cv2.imread(path)
    if bgr is None:
        return ImageResult(path=path, worst_score=0.0, passed=True, roi_results=[])

    resolved = _resolve_tool(tool, use_dummy=use_dummy)
    roi_results: list[RoiResult] = []
    worst = float("-inf")
    any_defect = False
    for i, roi in enumerate(rois_norm):
        crop = crop_norm(bgr, roi)
        if crop is None:
            continue
        score, amap = resolved.infer(crop)
        passed = verdict_passed(score, threshold)
        roi_results.append(
            RoiResult(
                roi_index=i,
                score=score,
                passed=passed,
                heatmap=normalize_map(amap),
            )
        )
        worst = max(worst, score)
        if not passed:
            any_defect = True
    if worst == float("-inf"):
        worst = 0.0
    return ImageResult(
        path=path,
        worst_score=worst,
        passed=not any_defect,
        roi_results=roi_results,
    )


def run_batch(
    tool: Optional[LoadedTool],
    paths: list[str],
    rois_norm: list[NormRect],
    threshold: float,
    *,
    use_dummy: bool = USE_DUMMY,
    should_cancel: Callable[[], bool] = lambda: False,
    on_image: Callable[[int, ImageResult], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BatchRunResult:
    """Run batch inspection. Checks should_cancel between images (stop-after-current)."""
    _resolve_tool(tool, use_dummy=use_dummy)
    results: list[ImageResult] = []
    skipped = 0
    cancelled = False
    total = len(paths)

    for i, path in enumerate(paths):
        try:
            if cv2.imread(path) is None:
                raise OSError(f"Could not read image: {path}")
            result = inspect_image_batch(
                tool, path, rois_norm, threshold, use_dummy=use_dummy)
            results.append(result)
            if on_image is not None:
                on_image(i, result)
        except Exception as exc:
            log.warning("Skipping image in batch: %s", path, exc_info=True)
            skipped += 1
        if on_progress is not None:
            on_progress(i + 1, total)
        if should_cancel():
            cancelled = True
            break

    return BatchRunResult(results=results, cancelled=cancelled, skipped_count=skipped)

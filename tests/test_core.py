"""Unit tests for core inspection logic (no Qt)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import (
    NormRect,
    crop_norm,
    inspect_image_batch,
    migrate_job,
    run_batch,
    verdict_passed,
)
from core.tools.registry import get_tool
from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.forgevision_tool import (
    load_threshold_from_files,
    parse_threshold,
)


class FakeLoadedTool:
    image_size = 256
    default_threshold = None

    def __init__(self, score: float):
        self.score = score

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        h, w = roi_bgr.shape[:2]
        return self.score, np.zeros((h, w), dtype=np.float32)


class RaisingLoadedTool:
    image_size = 256
    default_threshold = None

    def __init__(self, fail_on_call: int):
        self._call = 0
        self._fail_on = fail_on_call

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        self._call += 1
        if self._call == self._fail_on:
            raise RuntimeError("inference failed")
        h, w = roi_bgr.shape[:2]
        return 0.1, np.zeros((h, w), dtype=np.float32)


class SteppedLoadedTool:
    image_size = 256
    default_threshold = None

    def __init__(self, scores: list[float]):
        self._scores = list(scores)
        self._i = 0

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        score = self._scores[min(self._i, len(self._scores) - 1)]
        self._i += 1
        h, w = roi_bgr.shape[:2]
        return score, np.zeros((h, w), dtype=np.float32)


def _solid_bgr(h: int, w: int, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("score, threshold, expected_passed", [
    (0.3, 0.5, True),
    (0.5, 0.5, False),
    (0.6, 0.5, False),
    (0.49, 0.5, True),
])
def test_verdict_passed(score, threshold, expected_passed):
    assert verdict_passed(score, threshold) is expected_passed


def test_score_at_threshold_is_defect():
    assert verdict_passed(0.5, 0.5) is False


def test_parse_threshold_category_method_schema():
    data = {"bottle::patchcore": {"threshold": 0.123456}}
    assert parse_threshold(data, "bottle", "patchcore") == pytest.approx(0.123456)


def test_parse_threshold_underscore_key_fallback():
    data = {"bottle_patchcore": 0.75}
    assert parse_threshold(data, "bottle", "patchcore") == pytest.approx(0.75)


def test_parse_threshold_nested_category():
    data = {"bottle": {"patchcore": {"threshold": 0.42}}}
    assert parse_threshold(data, "bottle", "patchcore") == pytest.approx(0.42)


def test_parse_threshold_missing_returns_none():
    assert parse_threshold({}, "bottle", "patchcore") is None


def test_load_threshold_from_files(tmp_path: Path):
    payload = {"cable::autoencoder": {"threshold": 0.99}}
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(payload))
    assert load_threshold_from_files([path], "cable", "autoencoder") == pytest.approx(0.99)


def test_crop_norm_extracts_center_region():
    bgr = _solid_bgr(100, 200)
    rect = NormRect(0.25, 0.25, 0.5, 0.5)
    crop = crop_norm(bgr, rect)
    assert crop is not None
    assert crop.shape == (50, 100, 3)


def test_crop_norm_too_small_returns_none():
    bgr = _solid_bgr(100, 100)
    tiny = NormRect(0.0, 0.0, 0.04, 0.04)
    assert crop_norm(bgr, tiny) is None


def test_crop_norm_clamps_to_image_bounds():
    bgr = _solid_bgr(50, 50)
    rect = NormRect(-0.1, -0.1, 1.2, 1.2)
    crop = crop_norm(bgr, rect)
    assert crop is not None
    assert crop.shape[0] == 50 and crop.shape[1] == 50


def test_batch_image_defect_if_any_roi_exceeds_threshold(tmp_path: Path):
    img_path = tmp_path / "test.png"
    cv2.imwrite(str(img_path), _solid_bgr(64, 64))

    rois = [NormRect(0.1, 0.1, 0.3, 0.3), NormRect(0.5, 0.5, 0.3, 0.3)]
    tool: LoadedTool = SteppedLoadedTool([0.2, 0.8])
    threshold = 0.5

    result = inspect_image_batch(tool, str(img_path), rois, threshold, use_dummy=False)
    assert result.passed is False
    assert result.worst_score == pytest.approx(0.8)
    assert len(result.roi_results) == 2
    assert result.roi_results[0].passed is True
    assert result.roi_results[1].passed is False
    assert result.roi_results[0].heatmap is not None
    assert result.roi_results[1].heatmap is not None


def test_batch_image_pass_when_all_rois_below_threshold(tmp_path: Path):
    img_path = tmp_path / "pass.png"
    cv2.imwrite(str(img_path), _solid_bgr(64, 64))

    rois = [NormRect(0.1, 0.1, 0.4, 0.4)]
    tool: LoadedTool = FakeLoadedTool(0.1)
    result = inspect_image_batch(tool, str(img_path), rois, 0.5, use_dummy=False)

    assert result.passed is True
    assert result.worst_score == pytest.approx(0.1)


def test_run_batch_returns_one_result_per_path(tmp_path: Path):
    paths = []
    for name in ("a.png", "b.png"):
        p = tmp_path / name
        cv2.imwrite(str(p), _solid_bgr(32, 32))
        paths.append(str(p))

    rois = [NormRect(0.0, 0.0, 0.5, 0.5)]
    tool: LoadedTool = FakeLoadedTool(0.3)
    outcome = run_batch(tool, paths, rois, 0.5, use_dummy=False)

    assert len(outcome.results) == 2
    assert outcome.cancelled is False
    assert outcome.skipped_count == 0
    assert all(r.passed for r in outcome.results)
    assert {Path(r.path).name for r in outcome.results} == {"a.png", "b.png"}


def test_run_batch_cancellation_stops_early(tmp_path: Path):
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        p = tmp_path / name
        cv2.imwrite(str(p), _solid_bgr(32, 32))
        paths.append(str(p))

    loaded = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    rois = [NormRect(0.0, 0.0, 0.5, 0.5)]
    cancel_after = {"count": 0}

    def should_cancel() -> bool:
        return cancel_after["count"] >= 1

    def on_progress(done: int, total: int) -> None:
        if done >= 1:
            cancel_after["count"] = 1

    outcome = run_batch(
        loaded, paths, rois, 0.5, use_dummy=False,
        should_cancel=should_cancel, on_progress=on_progress)

    assert outcome.cancelled is True
    assert len(outcome.results) == 1
    assert outcome.skipped_count == 0


def test_run_batch_continues_after_per_image_inference_error(tmp_path: Path):
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        p = tmp_path / name
        cv2.imwrite(str(p), _solid_bgr(32, 32))
        paths.append(str(p))

    rois = [NormRect(0.0, 0.0, 0.5, 0.5)]
    tool: LoadedTool = RaisingLoadedTool(fail_on_call=2)
    outcome = run_batch(tool, paths, rois, 0.5, use_dummy=False)

    assert outcome.cancelled is False
    assert outcome.skipped_count == 1
    assert len(outcome.results) == 2


def test_run_batch_skips_unreadable_image(tmp_path: Path):
    good = tmp_path / "good.png"
    cv2.imwrite(str(good), _solid_bgr(32, 32))
    bad = tmp_path / "missing.png"
    loaded = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    rois = [NormRect(0.0, 0.0, 0.5, 0.5)]

    outcome = run_batch(
        loaded, [str(good), str(bad), str(good)], rois, 0.5, use_dummy=False)

    assert outcome.skipped_count == 1
    assert len(outcome.results) == 2
    assert outcome.cancelled is False


def test_migrate_job_from_legacy_category_method():
    legacy = {"category": "bottle", "method": "patchcore", "threshold": 0.5}
    migrated = migrate_job(legacy)
    assert migrated["tool"] == "AnomalyDetection"
    assert migrated["preset"] == "bottle::patchcore"
    assert migrated["threshold"] == 0.5


def test_migrate_job_leaves_new_schema_unchanged():
    job = {"tool": "Dummy", "preset": "default", "threshold": 0.1}
    assert migrate_job(job) == job

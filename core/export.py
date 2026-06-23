"""Qt-free export helpers for inspection results."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np

from core import BatchRunResult, ImageResult, RoiResult

CSV_COLUMNS = [
    "image filename",
    "roi index",
    "score",
    "verdict",
    "threshold",
    "tool",
    "preset",
]

ResultsInput = Union[
    list[RoiResult],
    list[ImageResult],
    BatchRunResult,
]


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """JET-colorize a normalized [0,1] heatmap (BGR, OpenCV)."""
    h8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(h8, cv2.COLORMAP_JET)


def save_heatmap_png(heatmap: np.ndarray, path: str | Path) -> None:
    """Write a colorized heatmap PNG."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), colorize_heatmap(heatmap)):
        raise OSError(f"Could not write heatmap PNG: {out}")


def _verdict_text(passed: bool) -> str:
    return "PASS" if passed else "DEFECT"


def _resolve_results(
    results: ResultsInput,
    job_metadata: dict[str, Any],
) -> tuple[str, list[Any], int]:
    if isinstance(results, BatchRunResult):
        return "batch", results.results, results.skipped_count
    if isinstance(results, list):
        if not results:
            return "empty", [], int(job_metadata.get("skipped_count", 0))
        if isinstance(results[0], ImageResult):
            return "batch", results, int(job_metadata.get("skipped_count", 0))
        if isinstance(results[0], RoiResult):
            return "single", results, 0
    raise TypeError(f"Unsupported results type: {type(results)!r}")


def export_csv(
    results: ResultsInput,
    path: str | Path,
    job_metadata: dict[str, Any],
) -> None:
    """Write inspection results to CSV (single-image or batch shape)."""
    mode, items, _ = _resolve_results(results, job_metadata)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    threshold = job_metadata.get("threshold", "")
    tool = job_metadata.get("tool", "")
    preset = job_metadata.get("preset", "")

    rows: list[dict[str, Any]] = []
    if mode == "single":
        source_image = job_metadata.get("source_image", "")
        image_name = Path(source_image).name if source_image else ""
        for roi in items:
            rows.append({
                "image filename": image_name,
                "roi index": roi.roi_index,
                "score": f"{roi.score:.6f}",
                "verdict": _verdict_text(roi.passed),
                "threshold": threshold,
                "tool": tool,
                "preset": preset,
            })
    elif mode == "batch":
        for image_result in items:
            rows.append({
                "image filename": Path(image_result.path).name,
                "roi index": "",
                "score": f"{image_result.worst_score:.6f}",
                "verdict": _verdict_text(image_result.passed),
                "threshold": threshold,
                "tool": tool,
                "preset": preset,
            })

    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _summary_stats(
    mode: str,
    items: list[Any],
    skipped_count: int,
) -> dict[str, int]:
    if mode == "single":
        pass_count = sum(1 for roi in items if roi.passed)
        defect_count = sum(1 for roi in items if not roi.passed)
        return {
            "total_images": 1,
            "pass_count": pass_count,
            "defect_count": defect_count,
            "skipped_count": skipped_count,
        }

    pass_count = sum(1 for image in items if image.passed)
    defect_count = sum(1 for image in items if not image.passed)
    return {
        "total_images": len(items),
        "pass_count": pass_count,
        "defect_count": defect_count,
        "skipped_count": skipped_count,
    }


def _write_heatmaps(
    mode: str,
    items: list[Any],
    output_dir: Path,
    job_metadata: dict[str, Any],
) -> list[str]:
    written: list[str] = []
    if mode == "single":
        source_image = job_metadata.get("source_image", "image")
        stem = Path(source_image).stem or "image"
        for roi in items:
            if roi.heatmap is None:
                continue
            name = f"{stem}_roi{roi.roi_index + 1}.png"
            target = output_dir / name
            save_heatmap_png(roi.heatmap, target)
            written.append(name)
        return written

    for image_result in items:
        stem = Path(image_result.path).stem or "image"
        image_level_saved = False
        for roi in image_result.roi_results:
            if roi.heatmap is None:
                continue
            name = f"{stem}_roi{roi.roi_index + 1}.png"
            save_heatmap_png(roi.heatmap, output_dir / name)
            written.append(name)
            image_level_saved = True
        if not image_level_saved and hasattr(image_result, "heatmap"):
            heatmap = getattr(image_result, "heatmap", None)
            if heatmap is not None:
                name = f"{stem}.png"
                save_heatmap_png(heatmap, output_dir / name)
                written.append(name)
    return written


def export_job_report(
    job_metadata: dict[str, Any],
    results: ResultsInput,
    output_dir: str | Path,
) -> Path:
    """Create an export folder with CSV, heatmaps, and manifest.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode, items, skipped_count = _resolve_results(results, job_metadata)
    metadata = dict(job_metadata)
    if "timestamp" not in metadata:
        metadata["timestamp"] = datetime.now(timezone.utc).isoformat()

    export_csv(results, out_dir / "results.csv", metadata)
    heatmap_files = _write_heatmaps(mode, items, out_dir, metadata)
    summary = _summary_stats(mode, items, skipped_count)

    manifest = {
        "job_metadata": metadata,
        "summary": summary,
        "heatmap_files": heatmap_files,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir

"""Qt-free batch execution of a pipeline over a folder of images.

Runs a pre-built :class:`PipelineGraph` once per image by overriding the source
image node(s), aggregates a per-image verdict/score, and produces a
:class:`BatchRunResult` that plugs directly into the existing export helpers
(``core.export.export_job_report`` / ``core.report_pdf.export_pdf_report``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2

from core import BatchRunResult, ImageResult
from core.pipeline.executor import execute
from core.pipeline.graph import PipelineGraph
from core.pipeline.node import SourceImageNode

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images_in_folder(folder: str | Path) -> list[str]:
    """Return sorted image file paths directly under *folder* (non-recursive)."""
    root = Path(folder)
    if not root.is_dir():
        return []
    return sorted(
        str(entry)
        for entry in root.iterdir()
        if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS
    )


def _set_source_images(graph: PipelineGraph, bgr) -> int:
    """Point every SourceImageNode at *bgr*; return the number overridden."""
    count = 0
    for node in graph.nodes.values():
        if isinstance(node, SourceImageNode):
            node._image = bgr  # batch override: SourceImageNode stores its array in _image
            count += 1
    return count


def extract_pipeline_verdict(
    outputs: dict[str, dict[str, Any]],
) -> tuple[bool, float, bool]:
    """Aggregate a pipeline run's outputs into (passed, worst_score, had_verdict).

    PASS only when every emitted ``verdict`` value is True. ``worst_score`` is the
    max of any ``score`` values (0.0 when none). ``had_verdict`` reports whether
    any verdict was present, so callers can distinguish "all passed" from "no
    verdict wired".
    """
    passed = True
    had_verdict = False
    worst: float | None = None
    for node_out in outputs.values():
        for value in node_out.values():
            kind = getattr(value, "kind", None)
            if kind == "verdict":
                had_verdict = True
                passed = passed and bool(value.data)
            elif kind == "score":
                try:
                    score = float(value.data)
                except (TypeError, ValueError):
                    continue
                worst = score if worst is None else max(worst, score)
    return passed, (worst if worst is not None else 0.0), had_verdict


def run_pipeline_over_image(graph: PipelineGraph, path: str) -> ImageResult:
    """Run *graph* against a single image file, returning its aggregate verdict.

    Raises ``OSError`` when the image cannot be read (so the batch can count it as
    skipped) and ``ValueError`` when the graph has no source image node.
    """
    bgr = cv2.imread(path)
    if bgr is None:
        raise OSError(f"Could not read image: {path}")
    if _set_source_images(graph, bgr) == 0:
        raise ValueError("Pipeline has no SourceImageNode to drive with batch images")

    result = execute(graph)
    passed, worst, _had_verdict = extract_pipeline_verdict(result.outputs)
    if result.failed_nodes:
        # A node error means the image could not be fully inspected → treat as defect.
        passed = False
    return ImageResult(path=path, worst_score=worst, passed=passed, roi_results=[])


def run_pipeline_batch(
    graph: PipelineGraph,
    paths: list[str],
    *,
    should_cancel: Callable[[], bool] = lambda: False,
    on_image: Callable[[int, ImageResult], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> BatchRunResult:
    """Run *graph* over *paths*, aggregating per-image verdicts.

    Cancellation is checked between images (stop-after-current). Unreadable images
    are counted as skipped rather than aborting the run.
    """
    results: list[ImageResult] = []
    skipped = 0
    cancelled = False
    total = len(paths)

    for index, path in enumerate(paths):
        if should_cancel():
            cancelled = True
            break
        try:
            image_result = run_pipeline_over_image(graph, path)
        except OSError:
            skipped += 1
            if on_progress is not None:
                on_progress(index + 1, total)
            continue
        results.append(image_result)
        if on_image is not None:
            on_image(index, image_result)
        if on_progress is not None:
            on_progress(index + 1, total)

    return BatchRunResult(results=results, cancelled=cancelled, skipped_count=skipped)


def write_batch_report(
    results: BatchRunResult,
    output_dir: str | Path,
    job_metadata: dict[str, Any],
    *,
    write_pdf: bool = False,
) -> dict[str, str]:
    """Write a batch report folder (CSV + manifest, optional PDF).

    Returns a dict of the artifacts written. The PDF is only attempted when
    ``write_pdf`` is True; missing reportlab surfaces as ``PdfExportError`` from
    ``core.report_pdf`` (callers decide whether to soft-skip).
    """
    from core.export import export_job_report

    out_dir = Path(output_dir)
    export_job_report(job_metadata, results, out_dir)
    artifacts = {
        "folder": str(out_dir),
        "csv": str(out_dir / "results.csv"),
        "manifest": str(out_dir / "manifest.json"),
    }
    if write_pdf:
        from core.report_pdf import export_pdf_report

        pdf_path = out_dir / "report.pdf"
        export_pdf_report(job_metadata, results, pdf_path)
        artifacts["pdf"] = str(pdf_path)
    return artifacts

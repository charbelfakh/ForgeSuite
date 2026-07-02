"""Qt-free PDF summary reports for inspection results."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from core.export import ResultsInput, _resolve_results, _verdict_text, colorize_heatmap


class PdfExportError(Exception):
    """Raised when PDF export cannot complete."""


def _require_reportlab():
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Image,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
        return colors, letter, getSampleStyleSheet, inch, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise PdfExportError(
            "PDF export requires reportlab. Install with: pip install reportlab"
        ) from exc


def _heatmap_image_flowable(heatmap, max_width: float, max_height: float):
    _, _, _, inch, Image, *_ = _require_reportlab()
    import cv2

    colored = colorize_heatmap(heatmap)
    ok, encoded = cv2.imencode(".png", colored)
    if not ok:
        raise PdfExportError("Could not encode heatmap for PDF embedding.")
    bio = BytesIO(encoded.tobytes())
    img = Image(bio, width=max_width * inch, height=max_height * inch)
    img.hAlign = "LEFT"
    return img


def export_pdf_report(
    job_metadata: dict[str, Any],
    results: ResultsInput,
    output_path: str | Path,
) -> Path:
    """Write a PDF summary report. Raises PdfExportError if reportlab is missing."""
    colors, letter, getSampleStyleSheet, inch, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle = _require_reportlab()

    mode, items, skipped_count = _resolve_results(results, job_metadata)
    metadata = dict(job_metadata)
    if "timestamp" not in metadata:
        metadata["timestamp"] = datetime.now(timezone.utc).isoformat()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(Paragraph("ForgeStation Inspection Report", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))

    header_rows = [
        ["Tool", str(metadata.get("tool", ""))],
        ["Preset", str(metadata.get("preset", ""))],
        ["Threshold", str(metadata.get("threshold", ""))],
        ["Timestamp", str(metadata.get("timestamp", ""))],
        ["Source folder", str(metadata.get("source_folder", ""))],
    ]
    if metadata.get("source_image"):
        header_rows.append(["Source image", Path(str(metadata["source_image"])).name])

    header_table = Table(header_rows, colWidths=[1.5 * inch, 4.5 * inch])
    header_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.25 * inch))

    if mode == "single":
        pass_count = sum(1 for roi in items if roi.passed)
        defect_count = sum(1 for roi in items if not roi.passed)
        total_images = 1
    else:
        pass_count = sum(1 for image in items if image.passed)
        defect_count = sum(1 for image in items if not image.passed)
        total_images = len(items)

    summary_rows = [
        ["Metric", "Value"],
        ["Total images", str(total_images)],
        ["Pass count", str(pass_count)],
        ["Defect count", str(defect_count)],
    ]
    if skipped_count:
        summary_rows.append(["Skipped count", str(skipped_count)])

    summary_table = Table(summary_rows, colWidths=[2.0 * inch, 2.0 * inch])
    summary_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]))
    story.append(Paragraph("Summary", styles["Heading2"]))
    story.append(summary_table)
    story.append(Spacer(1, 0.25 * inch))

    if mode == "single":
        pass_rows = [["Image", "ROI", "Score", "Verdict"]]
        source_name = Path(str(metadata.get("source_image", "image"))).name
        for roi in items:
            if roi.passed:
                pass_rows.append([
                    source_name,
                    str(roi.roi_index),
                    f"{roi.score:.6f}",
                    _verdict_text(roi.passed),
                ])
        defect_items = [(source_name, roi) for roi in items if not roi.passed]
    else:
        pass_rows = [["Image", "Score", "Verdict"]]
        defect_items = []
        for image_result in items:
            name = Path(image_result.path).name
            if image_result.passed:
                pass_rows.append([
                    name,
                    f"{image_result.worst_score:.6f}",
                    _verdict_text(image_result.passed),
                ])
            else:
                defect_items.append((name, image_result))

    if len(pass_rows) > 1:
        story.append(Paragraph("Passed Results", styles["Heading2"]))
        pass_table = Table(pass_rows, repeatRows=1)
        pass_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ]))
        story.append(pass_table)
        story.append(Spacer(1, 0.25 * inch))

    if defect_items:
        story.append(Paragraph("Defect Details", styles["Heading2"]))
        for label, item in defect_items:
            if mode == "single":
                roi = item
                story.append(Paragraph(
                    f"{label} — ROI {roi.roi_index}: score {roi.score:.6f}",
                    styles["Heading3"],
                ))
                if roi.heatmap is not None:
                    story.append(_heatmap_image_flowable(roi.heatmap, 2.5, 2.5))
            else:
                image_result = item
                story.append(Paragraph(
                    f"{label}: worst score {image_result.worst_score:.6f}",
                    styles["Heading3"],
                ))
                embedded = False
                for roi in image_result.roi_results:
                    if roi.heatmap is not None and not roi.passed:
                        story.append(Paragraph(f"ROI {roi.roi_index}", styles["Normal"]))
                        story.append(_heatmap_image_flowable(roi.heatmap, 2.5, 2.5))
                        embedded = True
                if not embedded:
                    story.append(Paragraph("(no heatmap available)", styles["Italic"]))
            story.append(Spacer(1, 0.15 * inch))

    doc = SimpleDocTemplate(str(out), pagesize=letter)
    doc.build(story)
    return out

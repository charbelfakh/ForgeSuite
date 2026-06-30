"""Object-detection result types (Qt-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

Point = tuple[float, float]
BoxCorners = tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class DetectionVisualGeometry:
    """Cached overlay geometry from image analysis (computed once at inference)."""

    center: Point
    x_tail: Point
    x_tip: Point
    y_tail: Point
    y_tip: Point
    box_corners: BoxCorners
    heading_deg: float
    directional: bool


@dataclass(frozen=True)
class Detection:
    """
    One detected object.

    cx/cy and box extents are in image pixel coordinates (not normalized).
    angle_deg is None for axis-aligned YOLO detect; set for OBB models (heading in [0, 360) degrees).
    corners_px holds four oriented box corners when provided by OBB inference.
    """

    cx: float
    cy: float
    width_px: float
    height_px: float
    angle_deg: float | None
    confidence: float
    class_id: int
    class_name: str
    directional: bool = False
    corners_px: BoxCorners | None = None
    visual: DetectionVisualGeometry | None = None
    # Pixel polygon (segment task): the instance mask outline, when available.
    mask_polygon: tuple[Point, ...] | None = None


def format_detection_rows(
    detections: Sequence[Detection],
    *,
    count: int | None = None,
    model_task: str | None = None,
) -> str:
    """Build a multi-line summary for the result panel."""
    total = int(count) if count is not None else len(detections)
    lines = [f"Detections: {total}"]
    task = str(model_task or "").strip().lower()
    if task in {"detect", "obb"}:
        lines[0] += f"  (model: {task})"
    for index, item in enumerate(detections, start=1):
        if item.angle_deg is None:
            angle_text = "—"
        else:
            angle_text = f"{item.angle_deg:.1f}"
        lines.append(
            f"#{index}  {item.class_name}  ({item.cx:.1f}, {item.cy:.1f})  "
            f"{angle_text}°  {item.confidence:.2f}"
        )
    if total > 0 and all(item.angle_deg is None for item in detections):
        lines.append("")
        if task == "detect":
            lines.append(
                "Angles are not available: this model was trained with Task = Detect. "
                "Retrain with Task = OBB and an OBB-labeled dataset to get axis angles."
            )
        else:
            lines.append("No angle values were returned for these detections.")
    return "\n".join(lines)

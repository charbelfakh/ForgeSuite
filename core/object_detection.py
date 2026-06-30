"""Qt-free object detection helpers (no ultralytics imports)."""

from __future__ import annotations

import logging
import math
from typing import Any, Protocol, Sequence

import cv2
import numpy as np

from core.tools.detection_types import (
    Detection,
    DetectionVisualGeometry,
    format_detection_rows,
)

log = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.25

__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "Detection",
    "DetectionVisualGeometry",
    "DetectionPredictor",
    "detection_mask_from_bgr",
    "detections_from_ultralytics_results",
    "detections_to_mask",
    "format_detection_rows",
    "format_yolo_obb_label_line",
    "geometry_angle_deg",
    "heading_deg_from_corners",
    "normalize_axis_angle_deg",
    "normalize_obb_angle_deg",
    "obb_yolo_label_lines_from_ultralytics_results",
    "run_detection",
    "warn_class_name_mismatch",
]

YOLO_OBB_COORD_DECIMALS = 6


class DetectionPredictor(Protocol):
    """Callable that returns raw model outputs for one BGR image."""

    def __call__(self, bgr: np.ndarray) -> Any: ...


def _class_name(class_names: Sequence[str], class_id: int) -> str:
    if 0 <= class_id < len(class_names):
        return str(class_names[class_id])
    return str(class_id)


def normalize_axis_angle_deg(rotation_rad: float) -> float:
    """
    Convert OBB rotation (radians) to a box-drawing angle in [0, 180) degrees.

    Used for OpenCV ``boxPoints`` geometry where width/height are fixed.
    """
    degrees = math.degrees(float(rotation_rad)) % 180.0
    if degrees < 0.0:
        degrees += 180.0
    return degrees


def geometry_angle_deg(angle_deg: float) -> float:
    """Map a [0, 360) heading to the equivalent box-drawing angle in [0, 180)."""
    degrees = float(angle_deg) % 180.0
    if degrees < 0.0:
        degrees += 180.0
    return degrees


def normalize_obb_angle_deg(rotation_rad: float) -> float:
    """Convert OBB rotation (radians) to a heading in [0, 360) degrees."""
    value = math.degrees(float(rotation_rad)) % 360.0
    if value < 0.0:
        value += 360.0
    return value


def heading_deg_from_corners(corners_px: np.ndarray) -> float:
    """Return a default heading in [0, 360) along the box long axis from four corners."""
    points = corners_px.reshape(4, 2).astype(np.float64)
    lengths = [
        float(np.hypot(*(points[(index + 1) % 4] - points[index])))
        for index in range(4)
    ]
    if lengths[0] <= lengths[1]:
        start = (points[0] + points[1]) / 2.0
        end = (points[2] + points[3]) / 2.0
    else:
        start = (points[1] + points[2]) / 2.0
        end = (points[3] + points[0]) / 2.0
    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    if math.hypot(dx, dy) <= 0.0:
        return 0.0
    return normalize_obb_angle_deg(math.atan2(dy, dx))


def _model_names_from_mapping(names: Any) -> list[str]:
    if isinstance(names, dict):
        ordered_keys = sorted(names.keys(), key=lambda key: int(key) if str(key).isdigit() else str(key))
        return [str(names[key]) for key in ordered_keys]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return []


def warn_class_name_mismatch(
    manifest_names: Sequence[str],
    model_names: Sequence[str],
    *,
    preset: str = "",
) -> None:
    """Log when model.names disagrees with manifest classes (round-trip guard)."""
    manifest = [str(name) for name in manifest_names]
    model = [str(name) for name in model_names]
    if manifest and model and manifest != model:
        log.warning(
            "Object-detection class-name mismatch for preset %s: manifest=%s model.names=%s",
            preset or "?",
            manifest,
            model,
        )


def _names_from_result(result: Any, fallback: Sequence[str]) -> list[str]:
    names = getattr(result, "names", None)
    parsed = _model_names_from_mapping(names)
    if parsed:
        return parsed
    return [str(name) for name in fallback]


def _append_detection(
    detections: list[Detection],
    *,
    cx: float,
    cy: float,
    width_px: float,
    height_px: float,
    angle_deg: float | None,
    confidence: float,
    class_id: int,
    class_names: Sequence[str],
    confidence_threshold: float,
    class_allowlist: set[int] | None,
    corners_px: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] | None = None,
    mask_polygon: tuple[tuple[float, float], ...] | None = None,
) -> None:
    if float(confidence) < confidence_threshold:
        return
    if class_allowlist is not None and int(class_id) not in class_allowlist:
        return
    if width_px <= 0.0 or height_px <= 0.0:
        return
    detections.append(
        Detection(
            cx=float(cx),
            cy=float(cy),
            width_px=float(width_px),
            height_px=float(height_px),
            angle_deg=angle_deg,
            confidence=float(confidence),
            class_id=int(class_id),
            class_name=_class_name(class_names, int(class_id)),
            corners_px=corners_px,
            mask_polygon=mask_polygon,
        )
    )


def _parse_obb_results(
    obb: Any,
    *,
    class_names: Sequence[str],
    confidence_threshold: float,
    class_allowlist: set[int] | None,
) -> list[Detection]:
    if obb is None or len(obb) == 0:
        return []

    detections: list[Detection] = []
    confidences = obb.conf.cpu().numpy()
    class_ids = obb.cls.cpu().numpy().astype(int)

    for index, (confidence, class_id) in enumerate(zip(confidences, class_ids)):
        corners_array = _obb_corners_pixel_from_index(obb, index)
        corners_tuple = tuple(
            (float(point[0]), float(point[1]))
            for point in corners_array.reshape(4, 2)
        )
        rect = cv2.minAreaRect(corners_array.astype(np.float32))
        (cx, cy), (width_px, height_px), _ = rect
        _append_detection(
            detections,
            cx=float(cx),
            cy=float(cy),
            width_px=float(width_px),
            height_px=float(height_px),
            angle_deg=heading_deg_from_corners(corners_array),
            confidence=confidence,
            class_id=int(class_id),
            class_names=class_names,
            confidence_threshold=confidence_threshold,
            class_allowlist=class_allowlist,
            corners_px=corners_tuple,
        )
    return detections


def _obb_corners_pixel_from_index(obb: Any, index: int) -> np.ndarray:
    """Return four (x, y) corner points in pixel coordinates for one OBB row."""
    xyxyxyxy = getattr(obb, "xyxyxyxy", None)
    if xyxyxyxy is not None:
        corners = xyxyxyxy.cpu().numpy()
        if corners.ndim == 3 and corners.shape[1:] == (4, 2):
            return corners[index].astype(np.float64)
        if corners.ndim == 2 and corners.shape == (4, 2):
            return corners.astype(np.float64)

    xywhr = obb.xywhr.cpu().numpy()
    cx, cy, width_px, height_px, rotation_rad = xywhr[index]
    rect = (
        (float(cx), float(cy)),
        (float(width_px), float(height_px)),
        float(math.degrees(float(rotation_rad))),
    )
    return cv2.boxPoints(rect).astype(np.float64)


def _normalize_obb_corners(
    corners_px: np.ndarray,
    *,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float, float, float, float, float]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive")

    flat: list[float] = []
    for x_px, y_px in corners_px.reshape(4, 2):
        x_norm = min(1.0, max(0.0, float(x_px) / float(image_width)))
        y_norm = min(1.0, max(0.0, float(y_px) / float(image_height)))
        flat.extend((x_norm, y_norm))
    return (
        flat[0],
        flat[1],
        flat[2],
        flat[3],
        flat[4],
        flat[5],
        flat[6],
        flat[7],
    )


def format_yolo_obb_label_line(
    class_id: int,
    corners_norm: Sequence[float],
) -> str:
    """Format one YOLO-OBB label row: ``class_index x1 y1 ... x4 y4`` (normalized)."""
    if len(corners_norm) != 8:
        raise ValueError("YOLO-OBB label rows require eight normalized coordinates")
    coords = " ".join(
        f"{float(value):.{YOLO_OBB_COORD_DECIMALS}f}" for value in corners_norm
    )
    return f"{int(class_id)} {coords}"


def obb_yolo_label_lines_from_ultralytics_results(
    results: Any,
    *,
    image_shape: tuple[int, int],
    confidence_threshold: float,
) -> list[str]:
    """
    Parse ultralytics OBB ``Results`` into YOLO-OBB label lines.

    Uses ``obb.xyxyxyxy`` when present, otherwise converts ``obb.xywhr`` to corners.
    """
    if not results:
        return []
    result = results[0]
    obb = getattr(result, "obb", None)
    if obb is None or len(obb) == 0:
        return []

    height, width = image_shape[:2]
    if width <= 0 or height <= 0:
        return []

    confidences = obb.conf.cpu().numpy()
    class_ids = obb.cls.cpu().numpy().astype(int)
    lines: list[str] = []
    for index, (confidence, class_id) in enumerate(zip(confidences, class_ids)):
        if float(confidence) < float(confidence_threshold):
            continue
        corners_px = _obb_corners_pixel_from_index(obb, index)
        corners_norm = _normalize_obb_corners(
            corners_px,
            image_width=width,
            image_height=height,
        )
        lines.append(format_yolo_obb_label_line(int(class_id), corners_norm))
    return lines


def _parse_box_results(
    boxes: Any,
    *,
    class_names: Sequence[str],
    confidence_threshold: float,
    class_allowlist: set[int] | None,
) -> list[Detection]:
    if boxes is None or len(boxes) == 0:
        return []

    detections: list[Detection] = []
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), confidence, class_id in zip(xyxy, confidences, class_ids):
        width_px = max(0.0, float(x2) - float(x1))
        height_px = max(0.0, float(y2) - float(y1))
        _append_detection(
            detections,
            cx=(float(x1) + float(x2)) / 2.0,
            cy=(float(y1) + float(y2)) / 2.0,
            width_px=width_px,
            height_px=height_px,
            angle_deg=None,
            confidence=confidence,
            class_id=class_id,
            class_names=class_names,
            confidence_threshold=confidence_threshold,
            class_allowlist=class_allowlist,
        )
    return detections


def _parse_segment_results(
    boxes: Any,
    masks: Any,
    *,
    class_names: Sequence[str],
    confidence_threshold: float,
    class_allowlist: set[int] | None,
) -> list[Detection]:
    """Parse YOLO-seg results: boxes plus a pixel mask polygon per instance."""
    if boxes is None or len(boxes) == 0:
        return []

    # masks.xy is a list of (N, 2) pixel-coordinate polygons, aligned to boxes.
    polygons = list(getattr(masks, "xy", []) or []) if masks is not None else []
    detections: list[Detection] = []
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    for index, ((x1, y1, x2, y2), confidence, class_id) in enumerate(
        zip(xyxy, confidences, class_ids)
    ):
        polygon = None
        if index < len(polygons) and polygons[index] is not None and len(polygons[index]):
            polygon = tuple((float(px), float(py)) for px, py in polygons[index])
        _append_detection(
            detections,
            cx=(float(x1) + float(x2)) / 2.0,
            cy=(float(y1) + float(y2)) / 2.0,
            width_px=max(0.0, float(x2) - float(x1)),
            height_px=max(0.0, float(y2) - float(y1)),
            angle_deg=None,
            confidence=confidence,
            class_id=class_id,
            class_names=class_names,
            confidence_threshold=confidence_threshold,
            class_allowlist=class_allowlist,
            mask_polygon=polygon,
        )
    return detections


def detections_from_ultralytics_results(
    results: Any,
    *,
    class_names: Sequence[str],
    image_shape: tuple[int, int],
    confidence_threshold: float,
    max_detections: int,
    class_allowlist: Sequence[int] | None = None,
    task: str = "detect",
) -> list[Detection]:
    """Parse ultralytics ``Results`` into :class:`Detection` rows (pixel coords)."""
    if not results:
        return []
    result = results[0]
    height, width = image_shape[:2]
    if width <= 0 or height <= 0:
        return []

    names = _names_from_result(result, class_names)
    warn_class_name_mismatch(class_names, names)
    allow = set(class_allowlist) if class_allowlist else None

    normalized_task = str(task or "detect").strip().lower()
    if normalized_task == "obb":
        obb = getattr(result, "obb", None)
        detections = _parse_obb_results(
            obb,
            class_names=names,
            confidence_threshold=confidence_threshold,
            class_allowlist=allow,
        )
    elif normalized_task == "segment":
        detections = _parse_segment_results(
            getattr(result, "boxes", None),
            getattr(result, "masks", None),
            class_names=names,
            confidence_threshold=confidence_threshold,
            class_allowlist=allow,
        )
    else:
        boxes = getattr(result, "boxes", None)
        detections = _parse_box_results(
            boxes,
            class_names=names,
            confidence_threshold=confidence_threshold,
            class_allowlist=allow,
        )

    detections.sort(key=lambda item: item.confidence, reverse=True)
    return detections[: max(1, int(max_detections))]


def classify_from_ultralytics_results(
    results: Any,
    *,
    class_names: Sequence[str] = (),
) -> tuple[str, float]:
    """Parse a YOLO-classify ``Results`` into ``(class_name, top1_confidence)``."""
    if not results:
        return ("", 0.0)
    result = results[0]
    probs = getattr(result, "probs", None)
    if probs is None:
        return ("", 0.0)
    top1 = int(getattr(probs, "top1", -1))
    confidence = float(getattr(probs, "top1conf", 0.0))
    names = _names_from_result(result, class_names)
    name = names[top1] if 0 <= top1 < len(names) else (str(top1) if top1 >= 0 else "")
    return (name, confidence)


def run_detection(
    predictor: DetectionPredictor,
    image_bgr: np.ndarray,
    *,
    class_names: Sequence[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    max_detections: int = 100,
    class_allowlist: Sequence[int] | None = None,
    task: str = "detect",
) -> list[Detection]:
    """Run *predictor* on *image_bgr* and return filtered detections."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    results = predictor(image_bgr)
    return detections_from_ultralytics_results(
        results,
        class_names=class_names,
        image_shape=image_bgr.shape[:2],
        confidence_threshold=confidence_threshold,
        max_detections=max_detections,
        class_allowlist=class_allowlist,
        task=task,
    )


def detections_to_mask(
    detections: Sequence[Detection],
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Build a float mask with detection boxes set to 1."""
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    for item in detections:
        if item.corners_px is not None:
            points = np.array(item.corners_px, dtype=np.int32)
            cv2.fillPoly(mask, [points], 1.0)
            continue
        if item.angle_deg is not None:
            rect = (
                (float(item.cx), float(item.cy)),
                (float(item.width_px), float(item.height_px)),
                geometry_angle_deg(float(item.angle_deg)),
            )
            points = cv2.boxPoints(rect).astype(np.int32)
            cv2.fillPoly(mask, [points], 1.0)
            continue
        x0 = max(0, int(round(item.cx - item.width_px / 2.0)))
        y0 = max(0, int(round(item.cy - item.height_px / 2.0)))
        x1 = min(width, int(round(item.cx + item.width_px / 2.0)))
        y1 = min(height, int(round(item.cy + item.height_px / 2.0)))
        mask[y0:y1, x0:x1] = 1.0
    return mask


def detection_mask_from_bgr(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
) -> np.ndarray:
    """Return a visualization mask for *detections* on *image_bgr*."""
    return detections_to_mask(detections, image_bgr.shape[:2])

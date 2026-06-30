"""Region-of-interest types, normalization, cropping, and overlays."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from core import NormRect


def _rotate_point(x: float, y: float, cx: float, cy: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = x - cx
    dy = y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


ROI_RECTANGLE = "rectangle"
ROI_CIRCLE = "circle"
ROI_FREEHAND = "freehand"
ROI_COMBINED = "combined"
ROI_TYPES = (ROI_RECTANGLE, ROI_CIRCLE, ROI_FREEHAND, ROI_COMBINED)

ROI_COMBINE_UNION = "union"
ROI_COMBINE_INTERSECTION = "intersection"
ROI_COMBINE_MODES = (ROI_COMBINE_UNION, ROI_COMBINE_INTERSECTION)

ROI_KEEP_INNER = "inner"
ROI_KEEP_OUTER = "outer"
ROI_KEEP_MODES = (ROI_KEEP_INNER, ROI_KEEP_OUTER)

ROI_NODE_TYPE_BY_KIND: dict[str, str] = {
    ROI_RECTANGLE: "RoiRectangleNode",
    ROI_CIRCLE: "RoiCircleNode",
    ROI_FREEHAND: "RoiFreehandNode",
}
ROI_KIND_BY_NODE_TYPE: dict[str, str] = {
    node_type: kind for kind, node_type in ROI_NODE_TYPE_BY_KIND.items()
}
ROI_NODE_TYPES = frozenset(ROI_KIND_BY_NODE_TYPE)

ROI_COMBINE_NODE = "RoiCombineNode"
ROI_SOURCE_NODE_TYPES = frozenset(set(ROI_NODE_TYPES) | {ROI_COMBINE_NODE})


def is_roi_node_type(node_type: str) -> bool:
    return node_type in ROI_NODE_TYPES


def is_roi_source_node_type(node_type: str) -> bool:
    """Node types that may wire an ROI output into downstream modules."""
    return node_type in ROI_SOURCE_NODE_TYPES


def fixed_roi_type_for_node(node_type: str) -> str:
    return ROI_KIND_BY_NODE_TYPE[node_type]


def default_roi_config_for_node(node_type: str) -> dict[str, Any]:
    return default_roi_config(fixed_roi_type_for_node(node_type))


def normalize_roi_config_for_node(node_type: str, config: dict[str, Any]) -> dict[str, Any]:
    return normalize_roi_config(
        {**config, "roi_type": fixed_roi_type_for_node(node_type)}
    )

_DEFAULT_RECTANGLE = {
    "roi_type": ROI_RECTANGLE,
    "center_x": 0.5,
    "center_y": 0.5,
    "width": 0.6,
    "height": 0.6,
    "rotation_deg": 0.0,
    "keep_mode": ROI_KEEP_INNER,
}

_DEFAULT_CIRCLE = {
    "roi_type": ROI_CIRCLE,
    "center_x": 0.5,
    "center_y": 0.5,
    "radius": 0.25,
    "rotation_deg": 0.0,
    "keep_mode": ROI_KEEP_INNER,
}

_DEFAULT_FREEHAND: dict[str, Any] = {
    "roi_type": ROI_FREEHAND,
    "points": [],
    "keep_mode": ROI_KEEP_INNER,
}

_DEFAULT_COMBINED: dict[str, Any] = {
    "roi_type": ROI_COMBINED,
    "parts": [],
    "mode": ROI_COMBINE_INTERSECTION,
    "keep_mode": ROI_KEEP_INNER,
}


def default_roi_config(roi_type: str = ROI_RECTANGLE) -> dict[str, Any]:
    if roi_type == ROI_CIRCLE:
        return dict(_DEFAULT_CIRCLE)
    if roi_type == ROI_FREEHAND:
        return dict(_DEFAULT_FREEHAND)
    if roi_type == ROI_COMBINED:
        return dict(_DEFAULT_COMBINED)
    return dict(_DEFAULT_RECTANGLE)


def flatten_roi_parts(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a combined ROI into a flat list of primitive shape configs."""
    cfg = normalize_roi_config(config)
    if cfg["roi_type"] != ROI_COMBINED:
        return [cfg]
    parts: list[dict[str, Any]] = []
    for part in cfg.get("parts") or []:
        if not isinstance(part, dict):
            continue
        parts.extend(flatten_roi_parts(part))
    return parts


def combine_roi_configs(
    roi_a: dict[str, Any],
    roi_b: dict[str, Any],
    *,
    mode: str = ROI_COMBINE_UNION,
) -> dict[str, Any]:
    """Merge two ROI configs into one combined ROI.

    Each part keeps its own ``keep_mode`` (inner/outer). The combine ``mode``
    applies to those per-part keep masks: union = OR, intersection = AND.
    """
    combine_mode = mode if mode in ROI_COMBINE_MODES else ROI_COMBINE_UNION
    parts = flatten_roi_parts(roi_a) + flatten_roi_parts(roi_b)
    return {
        "roi_type": ROI_COMBINED,
        "parts": parts,
        "mode": combine_mode,
        "keep_mode": ROI_KEEP_INNER,
    }


def rectangle_config_from_norm_rect(rect: NormRect) -> dict[str, Any]:
    return {
        "roi_type": ROI_RECTANGLE,
        "center_x": rect.x + rect.width / 2.0,
        "center_y": rect.y + rect.height / 2.0,
        "width": rect.width,
        "height": rect.height,
        "rotation_deg": 0.0,
        "keep_mode": ROI_KEEP_INNER,
    }


def _migrate_legacy_rect(config: dict[str, Any]) -> dict[str, Any]:
    if "x" not in config:
        return config
    rect = NormRect(
        float(config.get("x", 0.1)),
        float(config.get("y", 0.1)),
        float(config.get("width", 0.6)),
        float(config.get("height", 0.6)),
    )
    migrated = rectangle_config_from_norm_rect(rect)
    migrated["rotation_deg"] = float(config.get("rotation_deg", 0.0))
    return {**config, **migrated}


def normalize_roi_config(config: dict[str, Any]) -> dict[str, Any]:
    roi_type = str(config.get("roi_type", ROI_RECTANGLE))
    if roi_type not in ROI_TYPES:
        roi_type = ROI_RECTANGLE
    merged = {**default_roi_config(roi_type), **config, "roi_type": roi_type}
    if roi_type == ROI_COMBINED:
        raw_parts = merged.get("parts") or []
        parts: list[dict[str, Any]] = []
        for item in raw_parts:
            if isinstance(item, dict):
                parts.append(normalize_roi_config(item))
        merged["parts"] = parts
        combine_mode = str(merged.get("mode", ROI_COMBINE_UNION))
        merged["mode"] = combine_mode if combine_mode in ROI_COMBINE_MODES else ROI_COMBINE_UNION
    elif roi_type == ROI_RECTANGLE and "x" in config:
        merged = _migrate_legacy_rect(merged)
        merged["center_x"] = float(merged.get("center_x", 0.5))
        merged["center_y"] = float(merged.get("center_y", 0.5))
        merged["width"] = float(merged.get("width", 0.6))
        merged["height"] = float(merged.get("height", 0.6))
        merged["rotation_deg"] = float(merged.get("rotation_deg", 0.0))
    elif roi_type == ROI_CIRCLE:
        merged["center_x"] = float(merged.get("center_x", 0.5))
        merged["center_y"] = float(merged.get("center_y", 0.5))
        merged["radius"] = float(merged.get("radius", 0.25))
    else:
        raw_points = merged.get("points") or []
        points: list[tuple[float, float]] = []
        for item in raw_points:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                points.append((float(item[0]), float(item[1])))
        merged["points"] = points
    keep_mode = str(merged.get("keep_mode", ROI_KEEP_INNER))
    merged["keep_mode"] = keep_mode if keep_mode in ROI_KEEP_MODES else ROI_KEEP_INNER
    if roi_type == ROI_CIRCLE:
        merged["rotation_deg"] = float(merged.get("rotation_deg", 0.0))
    return merged


def transform_roi_config(
    config: dict[str, Any],
    transform: "Any",
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Reposition a reference-frame ROI onto a located part via a fixture transform.

    ``transform`` is a ``core.fixture.FixtureTransform``. Each normalized ROI point ``p``
    maps to ``p' = live + R(angle_delta)·(p - ref)``, with the rotation evaluated in pixel
    space (using ``width``/``height``) so image aspect ratio does not distort it.
    """
    cfg = normalize_roi_config(config)
    w = max(int(width), 1)
    h = max(int(height), 1)
    angle = transform.angle_delta_deg
    ref = (float(transform.ref_cx), float(transform.ref_cy))
    live = (float(transform.live_cx), float(transform.live_cy))

    def move(nx: float, ny: float) -> tuple[float, float]:
        # Work in pixels for a faithful rotation, then normalize back.
        px = (nx - ref[0]) * w
        py = (ny - ref[1]) * h
        rad = math.radians(angle)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        rx = px * cos_a - py * sin_a
        ry = px * sin_a + py * cos_a
        return live[0] + rx / w, live[1] + ry / h

    roi_type = cfg["roi_type"]
    if roi_type == ROI_COMBINED:
        cfg["parts"] = [
            transform_roi_config(part, transform, width=w, height=h)
            for part in cfg.get("parts") or []
        ]
        return cfg
    if roi_type == ROI_FREEHAND:
        cfg["points"] = [move(x, y) for x, y in cfg.get("points") or []]
        return cfg
    cfg["center_x"], cfg["center_y"] = move(cfg["center_x"], cfg["center_y"])
    cfg["rotation_deg"] = float(cfg.get("rotation_deg", 0.0)) + angle
    return cfg


def roi_axis_aligned_rect(config: dict[str, Any]) -> NormRect:
    """Best-effort axis-aligned bounding rectangle for summaries and legacy callers."""
    cfg = normalize_roi_config(config)
    roi_type = cfg["roi_type"]
    if roi_type == ROI_RECTANGLE:
        cx = cfg["center_x"]
        cy = cfg["center_y"]
        w = cfg["width"]
        h = cfg["height"]
        angle = math.radians(cfg["rotation_deg"])
        cos_a = abs(math.cos(angle))
        sin_a = abs(math.sin(angle))
        bw = w * cos_a + h * sin_a
        bh = w * sin_a + h * cos_a
        return NormRect(cx - bw / 2.0, cy - bh / 2.0, bw, bh)
    if roi_type == ROI_CIRCLE:
        r = cfg["radius"]
        cx = cfg["center_x"]
        cy = cfg["center_y"]
        diameter = r * 2.0
        return NormRect(cx - r, cy - r, diameter, diameter)
    if roi_type == ROI_COMBINED:
        parts = cfg.get("parts") or []
        if not parts:
            return NormRect(0.1, 0.1, 0.6, 0.6)
        rects = [roi_axis_aligned_rect(part) for part in parts]
        x1 = min(rect.x for rect in rects)
        y1 = min(rect.y for rect in rects)
        x2 = max(rect.x + rect.width for rect in rects)
        y2 = max(rect.y + rect.height for rect in rects)
        return NormRect(x1, y1, max(x2 - x1, 1e-6), max(y2 - y1, 1e-6))
    points = cfg.get("points") or []
    if not points:
        return NormRect(0.1, 0.1, 0.6, 0.6)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return NormRect(x1, y1, max(x2 - x1, 1e-6), max(y2 - y1, 1e-6))


def roi_summary(config: dict[str, Any]) -> str:
    cfg = normalize_roi_config(config)
    roi_type = cfg["roi_type"]
    keep = "outer" if cfg["keep_mode"] == ROI_KEEP_OUTER else "inner"
    keep_text = f"  keep={keep}" if keep == "outer" else ""
    if roi_type == ROI_CIRCLE:
        rot = cfg["rotation_deg"]
        rot_text = f"  {rot:.0f}°" if abs(rot) > 0.05 else ""
        return (
            f"circle @ ({cfg['center_x']:.2f}, {cfg['center_y']:.2f}) "
            f"r={cfg['radius']:.2f}{rot_text}{keep_text}"
        )
    if roi_type == ROI_FREEHAND:
        n = len(cfg.get("points") or [])
        return f"free-hand ({n} points){keep_text}"
    if roi_type == ROI_COMBINED:
        n = len(cfg.get("parts") or [])
        mode = cfg["mode"]
        return f"combined ({n} parts, {mode}){keep_text}"
    rot = cfg["rotation_deg"]
    rot_text = f"  {rot:.0f}°" if abs(rot) > 0.05 else ""
    return (
        f"rect @ ({cfg['center_x']:.2f}, {cfg['center_y']:.2f}) "
        f"{cfg['width']:.2f}×{cfg['height']:.2f}{rot_text}{keep_text}"
    )


def _apply_keep_mode_to_crop(crop: np.ndarray, mask: np.ndarray, keep_mode: str) -> np.ndarray:
    out = np.array(crop, copy=True)
    if keep_mode == ROI_KEEP_OUTER:
        out[mask > 0] = 0
    else:
        out[mask == 0] = 0
    return out


def _roi_shape_mask_full(bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Mask with 255 inside the shape geometry (ignore keep_mode)."""
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    roi_type = cfg["roi_type"]
    if roi_type == ROI_COMBINED:
        raise ValueError("Use _roi_keep_mask_full for combined ROI configs")
    if roi_type == ROI_CIRCLE:
        cx = int(round(cfg["center_x"] * w))
        cy = int(round(cfg["center_y"] * h))
        r = int(round(cfg["radius"] * min(w, h)))
        cv2.circle(mask, (cx, cy), r, 255, -1)
        return mask
    if roi_type == ROI_FREEHAND:
        points = cfg.get("points") or []
        if len(points) >= 3:
            pts = np.array(
                [[int(round(x * w)), int(round(y * h))] for x, y in points],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 255)
        return mask
    cx = cfg["center_x"] * w
    cy = cfg["center_y"] * h
    rw = cfg["width"] * w
    rh = cfg["height"] * h
    rect = ((cx, cy), (rw, rh), cfg["rotation_deg"])
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)
    return mask


def _roi_keep_mask_full(bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Mask with 255 where pixels should be kept for this ROI config."""
    cfg = normalize_roi_config(cfg)
    if cfg["roi_type"] == ROI_COMBINED:
        parts = cfg.get("parts") or []
        if not parts:
            h, w = bgr.shape[:2]
            return np.zeros((h, w), dtype=np.uint8)
        keep_masks = [_roi_keep_mask_full(bgr, part) for part in parts]
        combined = keep_masks[0]
        for keep_mask in keep_masks[1:]:
            if cfg["mode"] == ROI_COMBINE_INTERSECTION:
                combined = cv2.bitwise_and(combined, keep_mask)
            else:
                combined = cv2.bitwise_or(combined, keep_mask)
        return combined
    shape_mask = _roi_shape_mask_full(bgr, cfg)
    if cfg.get("keep_mode") == ROI_KEEP_OUTER:
        return cv2.bitwise_not(shape_mask)
    return shape_mask


def _crop_outer_full(bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray | None:
    mask = _roi_shape_mask_full(bgr, normalize_roi_config(cfg))
    if not np.any(mask):
        return None
    out = bgr.copy()
    out[mask > 0] = 0
    return out


def crop_rotated_rect_norm(
    bgr: np.ndarray,
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    rotation_deg: float,
    *,
    keep_mode: str = ROI_KEEP_INNER,
) -> np.ndarray | None:
    if keep_mode == ROI_KEEP_OUTER:
        return _crop_outer_full(
            bgr,
            {
                "roi_type": ROI_RECTANGLE,
                "center_x": center_x,
                "center_y": center_y,
                "width": width,
                "height": height,
                "rotation_deg": rotation_deg,
                "keep_mode": ROI_KEEP_OUTER,
            },
        )
    h, w = bgr.shape[:2]
    cx = center_x * w
    cy = center_y * h
    rw = width * w
    rh = height * h
    if rw < 5 or rh < 5:
        return None
    rect = ((cx, cy), (rw, rh), rotation_deg)
    box = cv2.boxPoints(rect).astype(np.float32)
    dst = np.array(
        [[0.0, rh - 1.0], [0.0, 0.0], [rw - 1.0, 0.0], [rw - 1.0, rh - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(box, dst)
    warped = cv2.warpPerspective(bgr, matrix, (int(round(rw)), int(round(rh))))
    mask = np.full((int(round(rh)), int(round(rw))), 255, dtype=np.uint8)
    return _apply_keep_mode_to_crop(warped, mask, ROI_KEEP_INNER)


def crop_circle_norm(
    bgr: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    *,
    keep_mode: str = ROI_KEEP_INNER,
) -> np.ndarray | None:
    if keep_mode == ROI_KEEP_OUTER:
        return _crop_outer_full(
            bgr,
            {
                "roi_type": ROI_CIRCLE,
                "center_x": center_x,
                "center_y": center_y,
                "radius": radius,
                "rotation_deg": 0.0,
                "keep_mode": ROI_KEEP_OUTER,
            },
        )
    h, w = bgr.shape[:2]
    scale = float(min(w, h))
    cx = int(round(center_x * w))
    cy = int(round(center_y * h))
    r = int(round(radius * scale))
    if r < 3:
        return None
    x1 = max(0, cx - r)
    y1 = max(0, cy - r)
    x2 = min(w, cx + r)
    y2 = min(h, cy + r)
    rw = x2 - x1
    rh = y2 - y1
    if rw < 5 or rh < 5:
        return None
    crop = bgr[y1:y2, x1:x2].copy()
    mask = np.zeros((rh, rw), dtype=np.uint8)
    local_cx = cx - x1
    local_cy = cy - y1
    cv2.circle(mask, (local_cx, local_cy), r, 255, -1)
    return _apply_keep_mode_to_crop(crop, mask, ROI_KEEP_INNER)


def crop_polygon_norm(
    bgr: np.ndarray,
    points_norm: list[tuple[float, float]],
    *,
    simplify_epsilon_px: float = 2.0,
    keep_mode: str = ROI_KEEP_INNER,
) -> np.ndarray | None:
    if keep_mode == ROI_KEEP_OUTER:
        return _crop_outer_full(
            bgr,
            {
                "roi_type": ROI_FREEHAND,
                "points": points_norm,
                "keep_mode": ROI_KEEP_OUTER,
            },
        )
    if len(points_norm) < 3:
        return None
    h, w = bgr.shape[:2]
    if w < 5 or h < 5:
        return None

    pts = np.array([[x * w, y * h] for x, y in points_norm], dtype=np.float32)
    if len(pts) >= 3:
        closed = pts.reshape(-1, 1, 2)
        pts = cv2.approxPolyDP(closed, simplify_epsilon_px, closed=True).reshape(-1, 2)
    if len(pts) < 3:
        return None

    int_pts = np.round(pts).astype(np.int32)
    x, y, rw, rh = cv2.boundingRect(int_pts)
    if rw < 5 or rh < 5:
        return None

    crop = bgr[y : y + rh, x : x + rw].copy()
    local = int_pts - np.array([x, y], dtype=np.int32)
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(mask, [local], 255)
    return _apply_keep_mode_to_crop(crop, mask, ROI_KEEP_INNER)


def crop_combined_norm(bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray | None:
    mask = _roi_keep_mask_full(bgr, cfg)
    if not np.any(mask):
        return None
    ys, xs = np.where(mask > 0)
    y1 = int(ys.min())
    y2 = int(ys.max()) + 1
    x1 = int(xs.min())
    x2 = int(xs.max()) + 1
    if (y2 - y1) < 5 or (x2 - x1) < 5:
        return None
    crop = bgr[y1:y2, x1:x2].copy()
    local_mask = mask[y1:y2, x1:x2]
    return _apply_keep_mode_to_crop(crop, local_mask, ROI_KEEP_INNER)


def crop_from_roi_config(bgr: np.ndarray, config: dict[str, Any]) -> np.ndarray | None:
    cfg = normalize_roi_config(config)
    keep_mode = cfg["keep_mode"]
    roi_type = cfg["roi_type"]
    if roi_type == ROI_COMBINED:
        return crop_combined_norm(bgr, cfg)
    if roi_type == ROI_CIRCLE:
        return crop_circle_norm(
            bgr, cfg["center_x"], cfg["center_y"], cfg["radius"], keep_mode=keep_mode
        )
    if roi_type == ROI_FREEHAND:
        return crop_polygon_norm(bgr, cfg.get("points") or [], keep_mode=keep_mode)
    if keep_mode == ROI_KEEP_OUTER:
        return crop_rotated_rect_norm(
            bgr,
            cfg["center_x"],
            cfg["center_y"],
            cfg["width"],
            cfg["height"],
            cfg["rotation_deg"],
            keep_mode=keep_mode,
        )
    if abs(cfg["rotation_deg"]) < 1e-6:
        rect = NormRect(
            cfg["center_x"] - cfg["width"] / 2.0,
            cfg["center_y"] - cfg["height"] / 2.0,
            cfg["width"],
            cfg["height"],
        )
        from core import crop_norm

        return crop_norm(bgr, rect)
    return crop_rotated_rect_norm(
        bgr,
        cfg["center_x"],
        cfg["center_y"],
        cfg["width"],
        cfg["height"],
        cfg["rotation_deg"],
        keep_mode=keep_mode,
    )


def _line_thickness(bgr: np.ndarray) -> int:
    h, w = bgr.shape[:2]
    return max(2, min(h, w) // 200 or 2)


def bgr_with_roi_overlay(bgr: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    out = np.array(bgr, copy=True)
    cfg = normalize_roi_config(config)
    roi_type = cfg["roi_type"]
    h, w = out.shape[:2]
    thickness = _line_thickness(out)
    color = (0, 255, 0)

    if roi_type == ROI_COMBINED:
        for part in cfg.get("parts") or []:
            out = bgr_with_roi_overlay(out, part)
        return out

    if roi_type == ROI_CIRCLE:
        cx = int(round(cfg["center_x"] * w))
        cy = int(round(cfg["center_y"] * h))
        r = int(round(cfg["radius"] * min(w, h)))
        cv2.circle(out, (cx, cy), r, color, thickness)
        angle = cfg["rotation_deg"]
        axis_len = r * 0.7
        x_tip = _rotate_point(cx + axis_len, cy, cx, cy, angle)
        y_tip = _rotate_point(cx, cy + axis_len, cx, cy, angle)
        cv2.line(out, (cx, cy), (int(round(x_tip[0])), int(round(x_tip[1]))), (0, 200, 255), 2)
        cv2.line(out, (cx, cy), (int(round(y_tip[0])), int(round(y_tip[1]))), (255, 180, 0), 2)
        cv2.drawMarker(out, (cx, cy), (0, 200, 255), cv2.MARKER_CROSS, 12, 2)
        return out

    if roi_type == ROI_FREEHAND:
        points = cfg.get("points") or []
        if len(points) >= 2:
            pts = np.array(
                [[int(round(x * w)), int(round(y * h))] for x, y in points],
                dtype=np.int32,
            )
            cv2.polylines(out, [pts], len(points) >= 3, color, thickness)
        return out

    cx = cfg["center_x"] * w
    cy = cfg["center_y"] * h
    rw = cfg["width"] * w
    rh = cfg["height"] * h
    rect = ((cx, cy), (rw, rh), cfg["rotation_deg"])
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.polylines(out, [box], True, color, thickness)
    cv2.drawMarker(out, (int(round(cx)), int(round(cy))), (0, 200, 255), cv2.MARKER_CROSS, 12, 2)
    return out

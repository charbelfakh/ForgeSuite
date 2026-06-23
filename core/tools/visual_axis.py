"""Image-based object axis estimation for OBB detections (Qt-free)."""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from core.object_detection import heading_deg_from_corners
from core.tools.detection_types import Detection, DetectionVisualGeometry
from core.tools.direction_resolver import (
    foreground_mask_from_gray,
    normalize_directional_angle_deg,
)

DEFAULT_SAMPLE_POS = 0.62
DEFAULT_AMBIGUITY_TOLERANCE = 0.10

__all__ = [
    "analyze_detection_visual_geometry",
    "object_oriented_box_corners_pixel",
    "object_xy_axes_pixel",
    "principal_axis_segment_pixel",
    "refine_detection_heading_from_image",
]


def _detection_region_mask(detection: Detection, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if detection.corners_px is not None:
        points = np.array(detection.corners_px, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
        return mask

    x0 = int(round(float(detection.cx) - float(detection.width_px) / 2.0))
    y0 = int(round(float(detection.cy) - float(detection.height_px) / 2.0))
    x1 = int(round(float(detection.cx) + float(detection.width_px) / 2.0))
    y1 = int(round(float(detection.cy) + float(detection.height_px) / 2.0))
    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    if x1 > x0 and y1 > y0:
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)
    return mask


def _body_mask_in_region(gray: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    """Foreground mask for darker screw bodies on a light background."""
    if not region_mask.any():
        return np.zeros_like(gray, dtype=np.uint8)

    roi = cv2.bitwise_and(gray, gray, mask=region_mask)
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    values = blurred[region_mask > 0].reshape(-1, 1).astype(np.uint8)
    if values.size < 20:
        return np.zeros_like(gray, dtype=np.uint8)

    _, thresholded = cv2.threshold(
        values,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    body = np.zeros_like(gray, dtype=np.uint8)
    body[region_mask > 0] = thresholded.reshape(-1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, kernel)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, kernel)
    return body


def _edge_points_in_mask(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return (N, 2) pixel coordinates of Canny edge points inside *mask*."""
    roi = cv2.bitwise_and(gray, gray, mask=mask)
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.bitwise_and(edges, mask)
    ys, xs = np.where(edges > 0)
    if len(xs) < 20:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])


def _convex_hull_diameter_axes_deg(points: np.ndarray) -> list[float]:
    """Candidate long-axis angles in [0, 180) from maximum (or tied) hull chords."""
    if points.shape[0] < 20:
        return []

    hull = cv2.convexHull(points.astype(np.float32))
    vertices = hull.reshape(-1, 2)
    if len(vertices) < 2:
        return []

    chords: list[tuple[float, float]] = []
    for index in range(len(vertices)):
        for other in range(index + 1, len(vertices)):
            delta = vertices[other] - vertices[index]
            dist = float(np.hypot(float(delta[0]), float(delta[1])))
            if dist <= 0.0:
                continue
            angle = math.degrees(math.atan2(float(delta[1]), float(delta[0]))) % 180.0
            chords.append((dist, angle))

    if not chords:
        return []

    best_dist = max(dist for dist, _angle in chords)
    tolerance = max(best_dist * 0.02, 2.0)
    axes = [
        angle
        for dist, angle in chords
        if dist >= best_dist - tolerance
    ]
    return list(dict.fromkeys(round(axis, 4) for axis in axes))


def _convex_hull_diameter_axis_deg(points: np.ndarray) -> float | None:
    axes = _convex_hull_diameter_axes_deg(points)
    if not axes:
        return None
    return axes[0]


def _pca_long_axis_deg(xs: np.ndarray, ys: np.ndarray) -> float | None:
    """Dominant elongation axis in [0, 180) from body-pixel PCA."""
    if len(xs) < 20:
        return None

    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    centered = coords - coords.mean(axis=0)
    covariance = np.cov(centered.T)
    if covariance.shape != (2, 2):
        return None

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major_index = int(np.argmax(eigenvalues))
    minor_value = float(np.min(eigenvalues))
    major_value = float(eigenvalues[major_index])
    if major_value <= 1.0 or minor_value / major_value > 0.40:
        return None

    vx, vy = eigenvectors[:, major_index]
    return math.degrees(math.atan2(float(vy), float(vx))) % 180.0


def _fitline_axis_from_body(
    body: np.ndarray,
) -> tuple[float, tuple[float, float]] | None:
    """Robust centerline angle and a point on the line from body pixels."""
    ys, xs = np.where(body > 0)
    if len(xs) < 20:
        return None

    points = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    line = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01)
    vx, vy, x0, y0 = (float(line[index][0]) for index in range(4))
    span = math.hypot(vx, vy)
    if span <= 1e-6:
        return None
    axis_deg = math.degrees(math.atan2(vy / span, vx / span)) % 180.0
    return axis_deg, (x0, y0)


def _angular_distance_deg(a_deg: float, b_deg: float) -> float:
    delta = abs(float(a_deg) - float(b_deg)) % 360.0
    return min(delta, 360.0 - delta)


def _heading_along_axis(axis_deg: float, preferred_heading_deg: float) -> float:
    """Pick ``axis_deg`` or ``axis_deg + 180`` closest to *preferred_heading_deg*."""
    candidate_a = normalize_directional_angle_deg(axis_deg)
    candidate_b = normalize_directional_angle_deg(axis_deg + 180.0)
    preferred = normalize_directional_angle_deg(preferred_heading_deg)
    if _angular_distance_deg(candidate_b, preferred) < _angular_distance_deg(
        candidate_a, preferred
    ):
        return candidate_b
    return candidate_a


def _edge_axis_deg_from_histogram(gray: np.ndarray, mask: np.ndarray) -> float | None:
    """Dominant edge orientation in [0, 180). Often perpendicular to the long axis."""
    roi = cv2.bitwise_and(gray, gray, mask=mask)
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.bitwise_and(edges, mask)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=60,
        maxLineGap=25,
    )
    if lines is None or len(lines) == 0:
        return None

    buckets: dict[int, float] = {}
    for x1, y1, x2, y2 in lines[:, 0]:
        length = float(math.hypot(float(x2) - float(x1), float(y2) - float(y1)))
        if length <= 0.0:
            continue
        angle = math.degrees(math.atan2(float(y2) - float(y1), float(x2) - float(x1))) % 180.0
        bucket = int(round(angle / 10.0)) * 10 % 180
        buckets[bucket] = buckets.get(bucket, 0.0) + length

    if not buckets:
        return None
    return float(max(buckets.items(), key=lambda item: item[1])[0])


def _projection_end_masks(
    xs: np.ndarray,
    ys: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(along, pos_end_mask, neg_end_mask)`` for outer 15% end caps."""
    if len(xs) < 20:
        return None

    axis_rad = math.radians(axis_deg)
    axis_x = math.cos(axis_rad)
    axis_y = math.sin(axis_rad)
    center_x, center_y = center

    along = (xs.astype(np.float64) - center_x) * axis_x + (ys.astype(np.float64) - center_y) * axis_y
    min_along = float(along.min())
    max_along = float(along.max())
    span = max_along - min_along
    if span <= 0.0:
        return None

    margin = max(span * 0.15, 2.0)
    neg_mask = along <= min_along + margin
    pos_mask = along >= max_along - margin
    return along, pos_mask, neg_mask


def _end_region_metrics(
    mask: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
) -> tuple[float, float, float, float]:
    """Return ``(pos_width, neg_width, pos_mass, neg_mass)`` at each long-axis end."""
    ys, xs = np.where(mask > 0)
    ends = _projection_end_masks(xs, ys, center, axis_deg)
    if ends is None:
        return 0.0, 0.0, 0.0, 0.0

    _along, pos_mask, neg_mask = ends
    axis_rad = math.radians(axis_deg)
    axis_x = math.cos(axis_rad)
    axis_y = math.sin(axis_rad)
    perp_x, perp_y = -axis_y, axis_x
    center_x, center_y = center
    across = (xs.astype(np.float64) - center_x) * perp_x + (ys.astype(np.float64) - center_y) * perp_y

    def spread(end_mask: np.ndarray) -> float:
        if int(end_mask.sum()) < 5:
            return 0.0
        values = across[end_mask]
        return float(values.max() - values.min())

    return (
        spread(pos_mask),
        spread(neg_mask),
        float(pos_mask.sum()),
        float(neg_mask.sum()),
    )


def _head_end_scores(pos_width: float, neg_width: float, pos_mass: float, neg_mass: float) -> tuple[float, float]:
    """Combine width and fill so the screw head outscores thread noise at the tip."""
    pos_score = pos_width + 0.45 * math.sqrt(max(pos_mass, 0.0))
    neg_score = neg_width + 0.45 * math.sqrt(max(neg_mass, 0.0))
    return pos_score, neg_score


def _score_contrast(pos_score: float, neg_score: float) -> float:
    max_score = max(pos_score, neg_score)
    min_score = min(pos_score, neg_score)
    if max_score <= 0.0:
        return 0.0
    return (max_score - min_score) / max_score


def _end_widths_on_contour(
    body: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
    *,
    half_long: float | None = None,
) -> tuple[float, float]:
    """Perpendicular spread in the outer 15% of the object along the long axis."""
    del half_long
    pos_width, neg_width, _pos_mass, _neg_mass = _end_region_metrics(body, center, axis_deg)
    return pos_width, neg_width


def _width_contrast(pos_width: float, neg_width: float) -> float:
    max_width = max(pos_width, neg_width)
    min_width = min(pos_width, neg_width)
    if max_width <= 0.0:
        return 0.0
    return (max_width - min_width) / max_width


def _pick_best_tied_hull_axis(
    gray: np.ndarray,
    region_mask: np.ndarray,
    center: tuple[float, float],
    candidates: list[float],
) -> float | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    body = _body_mask_in_region(gray, region_mask)
    roi = cv2.bitwise_and(gray, gray, mask=region_mask)
    edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 120)
    edges = cv2.bitwise_and(edges, region_mask)

    scored: list[tuple[float, bool, float]] = []
    for axis_deg in candidates:
        pos_body, neg_body, pos_mass, neg_mass = _end_region_metrics(body, center, axis_deg)
        pos_edges, neg_edges, _pos_em, _neg_em = _end_region_metrics(edges, center, axis_deg)
        pos_score, neg_score = _head_end_scores(pos_body, neg_body, pos_mass, neg_mass)
        edge_pos_score, edge_neg_score = _head_end_scores(pos_edges, neg_edges, 0.0, 0.0)
        agree = (pos_score > neg_score) == (edge_pos_score > edge_neg_score)
        contrast = _score_contrast(pos_score, neg_score)
        scored.append((axis_deg, agree, contrast))

    agreeing = [item for item in scored if item[1]]
    pool = agreeing if agreeing else scored
    # Along the long axis, head/tail width contrast is high; the short axis stays ambiguous.
    return max(pool, key=lambda item: item[2])[0]


def _pick_best_axis_by_head_tail_contrast(
    gray: np.ndarray,
    region_mask: np.ndarray,
    center: tuple[float, float],
    candidates: list[float],
) -> float | None:
    return _pick_best_tied_hull_axis(gray, region_mask, center, candidates)


def _choose_long_axis_deg(
    gray: np.ndarray,
    region_mask: np.ndarray,
    center: tuple[float, float],
) -> float | None:
    """Pick the long-axis angle in [0, 180) from visible object extent, not thread width."""
    body = _body_mask_in_region(gray, region_mask)
    ys, xs = np.where(body > 0)
    if len(xs) >= 20:
        fitline = _fitline_axis_from_body(body)
        if fitline is not None:
            return fitline[0]

        pca_axis = _pca_long_axis_deg(xs, ys)
        if pca_axis is not None:
            return pca_axis

    edge_points = _edge_points_in_mask(gray, region_mask)
    hull_axes = _convex_hull_diameter_axes_deg(edge_points)
    if hull_axes:
        picked = _pick_best_axis_by_head_tail_contrast(gray, region_mask, center, hull_axes)
        if picked is not None:
            return picked

    if len(xs) >= 20:
        body_points = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
        hull_axes = _convex_hull_diameter_axes_deg(body_points)
        if hull_axes:
            picked = _pick_best_axis_by_head_tail_contrast(gray, region_mask, center, hull_axes)
            if picked is not None:
                return picked

    edge_axis = _edge_axis_deg_from_histogram(gray, region_mask)
    candidates: list[float] = []
    if edge_axis is not None:
        # Thread edges align with the short axis; the screw long axis is usually orthogonal.
        candidates.append((edge_axis + 90.0) % 180.0)

    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) >= 25.0:
            corners = cv2.boxPoints(cv2.minAreaRect(contour))
            candidates.append(heading_deg_from_corners(corners) % 180.0)

    if not candidates:
        return edge_axis

    if len(xs) < 20:
        return candidates[0]

    best_axis = candidates[0]
    best_extent = -1.0
    for axis_deg in dict.fromkeys(round(c, 4) for c in candidates):
        axis_rad = math.radians(axis_deg)
        axis_x = math.cos(axis_rad)
        axis_y = math.sin(axis_rad)
        center_x, center_y = center
        projections = (xs.astype(np.float64) - center_x) * axis_x + (ys.astype(np.float64) - center_y) * axis_y
        low, high = np.percentile(projections, [5.0, 95.0])
        extent = float(high - low)
        if extent > best_extent:
            best_extent = extent
            best_axis = axis_deg
    return best_axis


def _end_width_samples(
    gray: np.ndarray,
    region_mask: np.ndarray,
    body: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
) -> tuple[float, float, float]:
    """Return body end scores as ``(pos, neg, contrast)``; edges only when body is ambiguous."""
    pos_body, neg_body, pos_mass, neg_mass = _end_region_metrics(body, center, axis_deg)
    pos_score, neg_score = _head_end_scores(pos_body, neg_body, pos_mass, neg_mass)
    contrast_body = _score_contrast(pos_score, neg_score)

    roi = cv2.bitwise_and(gray, gray, mask=region_mask)
    edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 120)
    edges = cv2.bitwise_and(edges, region_mask)
    pos_edges, neg_edges, _pos_em, _neg_em = _end_region_metrics(edges, center, axis_deg)
    edge_pos_score, edge_neg_score = _head_end_scores(pos_edges, neg_edges, 0.0, 0.0)
    contrast_edges = _score_contrast(edge_pos_score, edge_neg_score)

    if contrast_body >= DEFAULT_AMBIGUITY_TOLERANCE:
        return pos_score, neg_score, contrast_body

    if max(edge_pos_score, edge_neg_score) <= 0.0:
        return pos_score, neg_score, contrast_body

    return edge_pos_score, edge_neg_score, contrast_edges


def _resolve_head_to_tip_heading(
    gray: np.ndarray,
    region_mask: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
    *,
    ambiguity_tolerance: float = DEFAULT_AMBIGUITY_TOLERANCE,
) -> tuple[float, bool]:
    """
    Return ``(heading_deg, directional)`` pointing from the wider (head) end to the tip.
    """
    body = _body_mask_in_region(gray, region_mask)
    pos_score, neg_score, contrast = _end_width_samples(
        gray,
        region_mask,
        body,
        center,
        axis_deg,
    )

    if max(pos_score, neg_score) <= 0.0:
        return normalize_directional_angle_deg(axis_deg), False
    if contrast < ambiguity_tolerance:
        return normalize_directional_angle_deg(axis_deg), False

    # Higher score marks the head end. Heading points toward the narrower (tip) end.
    if pos_score > neg_score:
        return normalize_directional_angle_deg(axis_deg + 180.0), True
    return normalize_directional_angle_deg(axis_deg), True


def _resolve_heading_deg(
    gray: np.ndarray,
    region_mask: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
    detection: Detection,
) -> tuple[float, bool]:
    """
    Return a stable directional heading for overlay and refinement.

    Visible head-vs-tip width cues set the sign; the model heading is only a
    fallback when those cues are ambiguous.
    """
    heading, directional = _resolve_head_to_tip_heading(gray, region_mask, center, axis_deg)
    if directional:
        return heading, True
    if detection.angle_deg is not None:
        return _heading_along_axis(axis_deg, detection.angle_deg), False
    return heading, False


def _axis_segment_from_foreground_contour(
    gray: np.ndarray,
    mask: np.ndarray,
    detection: Detection,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    roi_gray = cv2.bitwise_and(gray, gray, mask=mask)
    body = _body_mask_in_region(gray, mask)
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(
            cv2.bitwise_and(foreground_mask_from_gray(roi_gray), mask),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 25.0:
        return None

    rect = cv2.minAreaRect(contour)
    (center_x, center_y), (width_px, height_px), _ = rect
    if width_px <= 0.0 or height_px <= 0.0:
        return None

    center = (float(center_x), float(center_y))
    half_long = max(float(width_px), float(height_px)) / 2.0
    axis_deg = _choose_long_axis_deg(gray, mask, center)
    if axis_deg is None:
        corners = cv2.boxPoints(rect)
        axis_deg = heading_deg_from_corners(corners) % 180.0

    heading, _directional = _resolve_heading_deg(gray, mask, center, axis_deg, detection)
    heading_rad = math.radians(heading)
    tip = (
        center[0] + math.cos(heading_rad) * half_long,
        center[1] + math.sin(heading_rad) * half_long,
    )
    tail = (
        center[0] - math.cos(heading_rad) * half_long,
        center[1] - math.sin(heading_rad) * half_long,
    )
    return center, tip, tail


def _object_center_pixel(body: np.ndarray, detection: Detection) -> tuple[float, float]:
    """Centroid of foreground body pixels, falling back to the detection center."""
    ys, xs = np.where(body > 0)
    if len(xs) < 20:
        return float(detection.cx), float(detection.cy)
    return float(np.mean(xs)), float(np.mean(ys))


def _object_half_extents_on_axis(
    body: np.ndarray,
    center: tuple[float, float],
    axis_deg: float,
) -> tuple[float, float]:
    """Return ``(half_long, half_short)`` from body-pixel spread along and across *axis_deg*."""
    ys, xs = np.where(body > 0)
    if len(xs) < 10:
        return 0.0, 0.0

    axis_rad = math.radians(axis_deg)
    axis_x = math.cos(axis_rad)
    axis_y = math.sin(axis_rad)
    perp_x, perp_y = -axis_y, axis_x
    center_x, center_y = center

    along = (xs.astype(np.float64) - center_x) * axis_x + (ys.astype(np.float64) - center_y) * axis_y
    across = (xs.astype(np.float64) - center_x) * perp_x + (ys.astype(np.float64) - center_y) * perp_y
    along_low, along_high = np.percentile(along, [5.0, 95.0])
    across_low, across_high = np.percentile(across, [5.0, 95.0])
    return (
        max(float(along_high - along_low) / 2.0, 1.0),
        max(float(across_high - across_low) / 2.0, 1.0),
    )


def _perpendicular_endpoints(
    center: tuple[float, float],
    x_tip: tuple[float, float],
    half_short: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``(y_tail, y_tip)`` perpendicular to the X tip direction."""
    center_x, center_y = center
    dx = float(x_tip[0]) - center_x
    dy = float(x_tip[1]) - center_y
    span = math.hypot(dx, dy)
    if span <= 0.0 or half_short <= 0.0:
        return center, center

    perp_x = -dy / span
    perp_y = dx / span
    y_tip = (center_x + perp_x * half_short, center_y + perp_y * half_short)
    y_tail = (center_x - perp_x * half_short, center_y - perp_y * half_short)
    return y_tail, y_tip


def _body_contour_min_area_halves(body: np.ndarray) -> tuple[float, float] | None:
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 25.0:
        return None
    _center, (width_px, height_px), _ = cv2.minAreaRect(contour)
    if width_px <= 0.0 or height_px <= 0.0:
        return None
    return max(float(width_px), float(height_px)) / 2.0, min(float(width_px), float(height_px)) / 2.0


def _geometry_from_axes(
    center: tuple[float, float],
    x_tail: tuple[float, float],
    x_tip: tuple[float, float],
    y_tail: tuple[float, float],
    y_tip: tuple[float, float],
    heading_deg: float,
    directional: bool,
) -> DetectionVisualGeometry:
    return DetectionVisualGeometry(
        center=center,
        x_tail=x_tail,
        x_tip=x_tip,
        y_tail=y_tail,
        y_tip=y_tip,
        box_corners=_oriented_box_corners_from_axes(center, x_tip, y_tip),
        heading_deg=heading_deg,
        directional=directional,
    )


def _build_detection_visual_geometry(
    gray: np.ndarray,
    region_mask: np.ndarray,
    detection: Detection,
) -> DetectionVisualGeometry | None:
    body = _body_mask_in_region(gray, region_mask)
    if not body.any():
        return None

    center = _object_center_pixel(body, detection)
    axis_deg = _choose_long_axis_deg(gray, region_mask, center)
    fitline = _fitline_axis_from_body(body)
    if fitline is not None:
        fit_axis, fit_center = fitline
        if axis_deg is None or min(
            abs(fit_axis - axis_deg),
            180.0 - abs(fit_axis - axis_deg),
        ) <= 20.0:
            axis_deg = fit_axis
            center = fit_center
    if axis_deg is None:
        segment = _axis_segment_from_foreground_contour(gray, region_mask, detection)
        if segment is None:
            return None
        center, x_tip, x_tail = segment
        heading_deg = normalize_directional_angle_deg(
            math.degrees(math.atan2(x_tip[1] - center[1], x_tip[0] - center[0]))
        )
        half_long = math.hypot(x_tip[0] - center[0], x_tip[1] - center[1])
        half_short = max(half_long * 0.15, 4.0)
        y_tail, y_tip = _perpendicular_endpoints(center, x_tip, half_short)
        return _geometry_from_axes(
            center,
            x_tail,
            x_tip,
            y_tail,
            y_tip,
            heading_deg,
            bool(detection.directional),
        )

    heading, directional = _resolve_heading_deg(
        gray,
        region_mask,
        center,
        axis_deg,
        detection,
    )
    half_long, half_short = _object_half_extents_on_axis(body, center, axis_deg)
    if half_long < 8.0:
        fallback = _body_contour_min_area_halves(body)
        if fallback is not None:
            half_long, half_short = fallback

    heading_rad = math.radians(heading)
    axis_x = math.cos(heading_rad)
    axis_y = math.sin(heading_rad)
    x_tip = (center[0] + axis_x * half_long, center[1] + axis_y * half_long)
    x_tail = (center[0] - axis_x * half_long, center[1] - axis_y * half_long)
    y_tail, y_tip = _perpendicular_endpoints(center, x_tip, half_short)
    return _geometry_from_axes(
        center,
        x_tail,
        x_tip,
        y_tail,
        y_tip,
        heading,
        directional,
    )


def analyze_detection_visual_geometry(
    image_bgr: np.ndarray,
    detection: Detection,
) -> DetectionVisualGeometry | None:
    """Run image-based axis/box analysis once and return cacheable overlay geometry."""
    if detection.visual is not None:
        return detection.visual
    if image_bgr is None or image_bgr.size == 0:
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    region_mask = _detection_region_mask(detection, gray.shape)
    if not region_mask.any():
        return None
    return _build_detection_visual_geometry(gray, region_mask, detection)


def object_xy_axes_pixel(
    image_bgr: np.ndarray,
    detection: Detection,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
] | None:
    """
    Return ``(center, x_tail, x_tip, y_tail, y_tip)`` from visible object structure.

    Axes follow the object long/short dimensions in the image, not the model box.
    """
    geometry = analyze_detection_visual_geometry(image_bgr, detection)
    if geometry is None:
        return None
    return (
        geometry.center,
        geometry.x_tail,
        geometry.x_tip,
        geometry.y_tail,
        geometry.y_tip,
    )


def _oriented_box_corners_from_axes(
    center: tuple[float, float],
    x_tip: tuple[float, float],
    y_tip: tuple[float, float],
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Build a box aligned to the resolved X/Y axes."""
    center_x, center_y = center
    long_x = float(x_tip[0]) - center_x
    long_y = float(x_tip[1]) - center_y
    half_long = math.hypot(long_x, long_y)
    if half_long <= 0.0:
        half_long = 1.0
    axis_x = long_x / half_long
    axis_y = long_y / half_long
    perp_x = -axis_y
    perp_y = axis_x
    half_short = math.hypot(float(y_tip[0]) - center_x, float(y_tip[1]) - center_y)
    half_short = max(half_short, 1.0)

    def corner(long_sign: float, short_sign: float) -> tuple[float, float]:
        return (
            center_x + axis_x * half_long * long_sign + perp_x * half_short * short_sign,
            center_y + axis_y * half_long * long_sign + perp_y * half_short * short_sign,
        )

    return (
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
        corner(1.0, 1.0),
        corner(-1.0, 1.0),
    )


def object_oriented_box_corners_pixel(
    image_bgr: np.ndarray,
    detection: Detection,
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
] | None:
    """Return four oriented box corners fitted to visible foreground inside the detection."""
    if detection.visual is not None:
        return detection.visual.box_corners

    geometry = analyze_detection_visual_geometry(image_bgr, detection)
    if geometry is not None:
        return geometry.box_corners

    if image_bgr is None or image_bgr.size == 0:
        return None
    region_mask = _detection_region_mask(detection, gray.shape)
    if not region_mask.any():
        return None

    body = _body_mask_in_region(gray, region_mask)
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        roi_gray = cv2.bitwise_and(gray, gray, mask=region_mask)
        contours, _ = cv2.findContours(
            cv2.bitwise_and(foreground_mask_from_gray(roi_gray), region_mask),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 25.0:
        return None

    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    return tuple((float(point[0]), float(point[1])) for point in corners.reshape(4, 2))


def principal_axis_segment_pixel(
    image_bgr: np.ndarray,
    detection: Detection,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """
    Estimate the visible object axis from image structure inside the detection.

    Returns ``(center, tip, tail)`` in pixel coordinates with tip toward the narrow end.
    """
    axes = object_xy_axes_pixel(image_bgr, detection)
    if axes is None:
        return None
    center, _x_tail, x_tip, _y_tail, _y_tip = axes
    heading_rad = math.atan2(x_tip[1] - center[1], x_tip[0] - center[0])
    half_long = math.hypot(x_tip[0] - center[0], x_tip[1] - center[1])
    tail = (
        center[0] - math.cos(heading_rad) * half_long,
        center[1] - math.sin(heading_rad) * half_long,
    )
    return center, x_tip, tail


def refine_detection_heading_from_image(
    image_bgr: np.ndarray,
    detection: Detection,
) -> Detection:
    """Promote a detection heading from visible image structure when possible."""
    if detection.angle_deg is None:
        return detection

    geometry = analyze_detection_visual_geometry(image_bgr, detection)
    if geometry is None:
        return detection

    return replace(
        detection,
        cx=float(geometry.center[0]),
        cy=float(geometry.center[1]),
        angle_deg=geometry.heading_deg,
        directional=geometry.directional,
        visual=geometry,
    )

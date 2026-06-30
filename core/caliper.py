"""Qt-free caliper measurement primitives (pixel resolution)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class DistanceMeasurementGeometry:
    """Geometry backing a distance measurement, in image pixel coordinates."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    scan_start: tuple[float, float]
    scan_end: tuple[float, float]


@dataclass(frozen=True)
class AngleMeasurementGeometry:
    """Geometry backing an angle measurement, in image pixel coordinates."""

    line1_start: tuple[float, float]
    line1_end: tuple[float, float]
    line2_start: tuple[float, float]
    line2_end: tuple[float, float]
    vertex: tuple[float, float] | None = None


@dataclass(frozen=True)
class PositionMeasurementGeometry:
    """Geometry backing a position measurement, in image pixel coordinates."""

    scan_start: tuple[float, float]
    scan_end: tuple[float, float]
    edge_point: tuple[float, float]


@dataclass(frozen=True)
class CircleMeasurementGeometry:
    """Geometry backing a fitted-circle measurement, in image pixel coordinates."""

    center: tuple[float, float]
    radius: float


MeasurementGeometry = (
    DistanceMeasurementGeometry
    | AngleMeasurementGeometry
    | PositionMeasurementGeometry
    | CircleMeasurementGeometry
)


@dataclass(frozen=True)
class Measurement:
    """General measurement payload for current and future measure types."""

    measure_type: str
    value: float
    unit: str
    geometry: MeasurementGeometry


@dataclass(frozen=True)
class Calibration:
    """Linear pixel→millimetre calibration (isotropic).

    ``mm_per_px`` is the physical size of one pixel. Distance/position measurements
    multiply by this factor; angles are scale-invariant and pass through unchanged.
    """

    mm_per_px: float

    def to_mm(self, value_px: float) -> float:
        return float(value_px) * float(self.mm_per_px)


def calibrate_measurement(measurement: Measurement, calibration: Calibration) -> Measurement:
    """Return a copy of *measurement* converted to millimetres where meaningful.

    ``distance`` and ``position`` are scaled to ``mm``; ``angle`` (deg) is returned
    unchanged. Geometry (pixel coordinates) is preserved for overlay drawing.
    """
    if measurement.measure_type in ("distance", "position", "diameter", "radius"):
        return Measurement(
            measure_type=measurement.measure_type,
            value=calibration.to_mm(measurement.value),
            unit="mm",
            geometry=measurement.geometry,
        )
    return measurement


@dataclass(frozen=True)
class ProfileEdge:
    """One detected 1D edge in a sampled intensity profile.

    ``position`` is the integer (pixel-resolution) peak index. ``subpixel_position``
    is an optional refined float location along the profile; when ``None`` the edge
    is at integer resolution.
    """

    position: int
    polarity: int  # +1 rising, -1 falling
    strength: float
    subpixel_position: float | None = None

    @property
    def scan_position(self) -> float:
        """Refined position when available, else the integer peak position."""
        return float(self.subpixel_position) if self.subpixel_position is not None else float(self.position)


@dataclass(frozen=True)
class ScanLine:
    """Scan line in image pixel coordinates."""

    start: tuple[float, float]
    end: tuple[float, float]
    band_width: int = 3


@dataclass(frozen=True)
class ScanRegion:
    """Region-derived scan definition in image pixel coordinates."""

    x: float
    y: float
    width: float
    height: float
    axis: Literal["horizontal", "vertical"] = "horizontal"


EdgeFinder = Callable[[np.ndarray], list[ProfileEdge]]
LineFitter = Callable[[np.ndarray, ScanLine], tuple[float, tuple[float, float]] | None]


def default_edge_finder(profile_1d: np.ndarray) -> list[ProfileEdge]:
    """
    Detect integer-position edge peaks from profile gradient.

    This intentionally returns pixel-resolution positions. A future sub-pixel
    implementation can be swapped in behind the same ``EdgeFinder`` signature.
    """
    profile = np.asarray(profile_1d, dtype=np.float32).reshape(-1)
    if profile.size < 3:
        return []
    grad = np.diff(profile)
    if grad.size < 3:
        return []

    edges: list[ProfileEdge] = []
    for index in range(1, grad.size - 1):
        value = float(grad[index])
        prev_value = float(grad[index - 1])
        next_value = float(grad[index + 1])
        if value > 0.0 and value >= prev_value and value > next_value:
            edges.append(ProfileEdge(position=index + 1, polarity=1, strength=abs(value)))
        elif value < 0.0 and value <= prev_value and value < next_value:
            edges.append(ProfileEdge(position=index + 1, polarity=-1, strength=abs(value)))
    return edges


def _parabolic_peak_offset(g_prev: float, g_at: float, g_next: float) -> float:
    """Sub-sample offset of a peak from a 3-point parabola fit, clamped to [-0.5, 0.5].

    Uses the magnitudes of the gradient at (i-1, i, i+1). Returns 0.0 when the
    curvature is degenerate (flat or non-peaked).
    """
    denom = (g_prev - 2.0 * g_at + g_next)
    if abs(denom) < 1e-12:
        return 0.0
    offset = 0.5 * (g_prev - g_next) / denom
    if offset > 0.5:
        return 0.5
    if offset < -0.5:
        return -0.5
    return float(offset)


def subpixel_edge_finder(profile_1d: np.ndarray) -> list[ProfileEdge]:
    """Like :func:`default_edge_finder` but refines each peak to sub-pixel position.

    Parabolic interpolation around the gradient magnitude peak yields a fractional
    offset added to the integer position. Same ``EdgeFinder`` signature, so it can
    be swapped in wherever the default finder is used.
    """
    profile = np.asarray(profile_1d, dtype=np.float32).reshape(-1)
    edges = default_edge_finder(profile)
    if not edges:
        return edges
    grad = np.diff(profile)
    refined: list[ProfileEdge] = []
    for edge in edges:
        # edge.position is index+1 in profile space; gradient peak sits at index = position-1.
        gi = edge.position - 1
        if 1 <= gi < grad.size - 1:
            offset = _parabolic_peak_offset(
                abs(float(grad[gi - 1])),
                abs(float(grad[gi])),
                abs(float(grad[gi + 1])),
            )
        else:
            offset = 0.0
        # grad[i] is the finite difference centred at profile coord i+0.5, but the
        # integer finder labels the peak as i+1. Subtract the half-pixel convention
        # bias so the refined position sits on the true edge. (This cancels in the
        # distance between two edges, so the pixel path is unaffected.)
        refined.append(
            ProfileEdge(
                position=edge.position,
                polarity=edge.polarity,
                strength=edge.strength,
                subpixel_position=float(edge.position) - 0.5 + offset,
            )
        )
    return refined


def _scan_line_from_region(region: ScanRegion) -> ScanLine:
    if region.axis == "horizontal":
        cy = region.y + region.height * 0.5
        return ScanLine(
            start=(region.x, cy),
            end=(region.x + region.width, cy),
            band_width=max(1, int(round(region.height))),
        )
    cx = region.x + region.width * 0.5
    return ScanLine(
        start=(cx, region.y),
        end=(cx, region.y + region.height),
        band_width=max(1, int(round(region.width))),
    )


def _sample_profile(gray: np.ndarray, scan_line: ScanLine) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x1, y1 = scan_line.start
    x2, y2 = scan_line.end
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty(
            (0,), dtype=np.float32
        )

    steps = max(2, int(round(length)) + 1)
    ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    xs = np.float32(x1) + ts * np.float32(dx)
    ys = np.float32(y1) + ts * np.float32(dy)

    h, w = gray.shape[:2]
    nx = -dy / length
    ny = dx / length
    half_band = max(0, int(scan_line.band_width) // 2)

    samples = np.zeros((steps,), dtype=np.float32)
    sample_count = 0
    for offset in range(-half_band, half_band + 1):
        ox = xs + np.float32(nx * offset)
        oy = ys + np.float32(ny * offset)
        xi = np.clip(np.rint(ox), 0, w - 1).astype(np.int32)
        yi = np.clip(np.rint(oy), 0, h - 1).astype(np.int32)
        samples += gray[yi, xi].astype(np.float32)
        sample_count += 1
    samples /= max(1, sample_count)
    return samples, xs, ys


def _select_edge_pair(
    edges: list[ProfileEdge],
    *,
    edge_select: Literal["outer", "widest", "inner", "first_pair", "strongest_two"],
) -> tuple[ProfileEdge, ProfileEdge] | None:
    if len(edges) < 2:
        return None
    ordered = sorted(edges, key=lambda item: item.position)
    if edge_select in {"outer", "widest"}:
        return ordered[0], ordered[-1]
    if edge_select == "first_pair":
        return ordered[0], ordered[1]
    if edge_select == "strongest_two":
        strongest = sorted(edges, key=lambda item: item.strength, reverse=True)[:2]
        strongest.sort(key=lambda item: item.position)
        return strongest[0], strongest[1]
    if edge_select == "inner":
        best_pair: tuple[ProfileEdge, ProfileEdge] | None = None
        best_span = float("inf")
        for idx in range(len(ordered) - 1):
            left = ordered[idx]
            right = ordered[idx + 1]
            span = float(right.position - left.position)
            if span < best_span:
                best_span = span
                best_pair = (left, right)
        return best_pair
    return ordered[0], ordered[-1]


def _point_on_scan(xs: np.ndarray, ys: np.ndarray, position: float) -> tuple[float, float]:
    """Point along the sampled scan at *position*.

    Integer positions index directly (pixel resolution); fractional positions are
    linearly interpolated between neighbouring samples (sub-pixel resolution).
    """
    last = max(0, len(xs) - 1)
    clamped = float(np.clip(position, 0.0, float(last)))
    low = int(math.floor(clamped))
    high = min(low + 1, last)
    frac = clamped - low
    x = float(xs[low]) * (1.0 - frac) + float(xs[high]) * frac
    y = float(ys[low]) * (1.0 - frac) + float(ys[high]) * frac
    return x, y


def _prepare_scan_edges(
    bgr: np.ndarray,
    *,
    scan_line: ScanLine | None = None,
    scan_region: ScanRegion | None = None,
    polarity: Literal["any", "rising", "falling"] = "any",
    min_strength: float = 10.0,
    edge_finder: EdgeFinder = default_edge_finder,
) -> tuple[ScanLine, np.ndarray, np.ndarray, np.ndarray, list[ProfileEdge]] | None:
    """Sample a scan profile and return qualifying profile edges."""
    if (scan_line is None) == (scan_region is None):
        raise ValueError("Provide exactly one of scan_line or scan_region")
    if bgr is None or bgr.size == 0:
        return None

    line = scan_line if scan_line is not None else _scan_line_from_region(scan_region)  # type: ignore[arg-type]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else np.asarray(bgr)
    profile, xs, ys = _sample_profile(gray, line)
    if profile.size < 2:
        return None

    edges = edge_finder(profile)
    if polarity == "rising":
        edges = [item for item in edges if item.polarity > 0]
    elif polarity == "falling":
        edges = [item for item in edges if item.polarity < 0]
    edges = [item for item in edges if item.strength >= float(min_strength)]
    return line, profile, xs, ys, edges


def _select_single_edge(
    edges: list[ProfileEdge],
    *,
    edge_select: Literal["first", "last", "strongest"],
) -> ProfileEdge | None:
    """Select one profile edge. Default policy elsewhere is ``first`` along the scan."""
    if not edges:
        return None
    ordered = sorted(edges, key=lambda item: item.position)
    if edge_select == "last":
        return ordered[-1]
    if edge_select == "strongest":
        return max(edges, key=lambda item: item.strength)
    return ordered[0]


def measure_distance(
    bgr: np.ndarray,
    *,
    scan_line: ScanLine | None = None,
    scan_region: ScanRegion | None = None,
    edge_select: Literal["outer", "widest", "inner", "first_pair", "strongest_two"] = "outer",
    polarity: Literal["any", "rising", "falling"] = "any",
    min_strength: float = 10.0,
    edge_finder: EdgeFinder = default_edge_finder,
    subpixel: bool = False,
) -> Measurement | None:
    """
    Measure pixel distance between two selected edges along a scan profile.

    Returns ``None`` when fewer than two qualifying edges exist. When ``subpixel``
    is True (and the default edge finder is in use), edges are refined to sub-pixel
    resolution via parabolic interpolation; pixel resolution is the default.
    """
    finder = edge_finder
    if subpixel and edge_finder is default_edge_finder:
        finder = subpixel_edge_finder
    prepared = _prepare_scan_edges(
        bgr,
        scan_line=scan_line,
        scan_region=scan_region,
        polarity=polarity,
        min_strength=min_strength,
        edge_finder=finder,
    )
    if prepared is None:
        return None

    line, _profile, xs, ys, edges = prepared
    pair = _select_edge_pair(edges, edge_select=edge_select)
    if pair is None:
        return None

    left, right = pair
    p1 = _point_on_scan(xs, ys, left.scan_position if subpixel else left.position)
    p2 = _point_on_scan(xs, ys, right.scan_position if subpixel else right.position)
    distance_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return Measurement(
        measure_type="distance",
        value=distance_px,
        unit="px",
        geometry=DistanceMeasurementGeometry(
            p1=p1,
            p2=p2,
            scan_start=(float(line.start[0]), float(line.start[1])),
            scan_end=(float(line.end[0]), float(line.end[1])),
        ),
    )


def measure_position(
    bgr: np.ndarray,
    *,
    scan_line: ScanLine | None = None,
    scan_region: ScanRegion | None = None,
    edge_select: Literal["first", "last", "strongest"] = "first",
    polarity: Literal["any", "rising", "falling"] = "any",
    min_strength: float = 10.0,
    edge_finder: EdgeFinder = default_edge_finder,
    subpixel: bool = False,
) -> Measurement | None:
    """
    Measure one edge location along a scan profile.

    The returned value is the pixel distance from ``scan_start`` to the selected
    edge point (origin = scan start, 0 px). Returns ``None`` when no qualifying
    edge exists. When ``subpixel`` is True (with the default edge finder), the edge
    point is refined to sub-pixel resolution; pixel resolution is the default.
    """
    finder = edge_finder
    if subpixel and edge_finder is default_edge_finder:
        finder = subpixel_edge_finder
    prepared = _prepare_scan_edges(
        bgr,
        scan_line=scan_line,
        scan_region=scan_region,
        polarity=polarity,
        min_strength=min_strength,
        edge_finder=finder,
    )
    if prepared is None:
        return None

    line, _profile, xs, ys, edges = prepared
    edge = _select_single_edge(edges, edge_select=edge_select)
    if edge is None:
        return None

    edge_point = _point_on_scan(xs, ys, edge.scan_position if subpixel else edge.position)
    position_px = float(
        np.hypot(
            edge_point[0] - float(line.start[0]),
            edge_point[1] - float(line.start[1]),
        )
    )
    return Measurement(
        measure_type="position",
        value=position_px,
        unit="px",
        geometry=PositionMeasurementGeometry(
            scan_start=(float(line.start[0]), float(line.start[1])),
            scan_end=(float(line.end[0]), float(line.end[1])),
            edge_point=edge_point,
        ),
    )


def _band_mask(height: int, width: int, scan_line: ScanLine) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    start = (int(round(scan_line.start[0])), int(round(scan_line.start[1])))
    end = (int(round(scan_line.end[0])), int(round(scan_line.end[1])))
    cv2.line(mask, start, end, 255, thickness=max(1, int(scan_line.band_width)))
    return mask


def _edge_points_in_band(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return (N, 2) pixel coordinates of Canny edge points inside *mask*."""
    roi = cv2.bitwise_and(gray, gray, mask=mask)
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.bitwise_and(edges, mask)
    ys, xs = np.where(edges > 0)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])


def fit_line_in_region(
    bgr: np.ndarray,
    scan_region: ScanLine,
    *,
    min_edge_points: int = 20,
) -> tuple[float, tuple[float, float]] | None:
    """
    Fit a robust line direction inside a scan band.

    Default implementation finds Canny edge points in the band (same spirit as
    ``visual_axis``) and uses ``cv2.fitLine`` with ``DIST_HUBER``. Returns
    ``None`` when too few edge points are available. A future RANSAC or
    sub-pixel fitter can replace this behind the same callable signature.
    """
    if bgr is None or bgr.size == 0:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else np.asarray(bgr)
    height, width = gray.shape[:2]
    mask = _band_mask(height, width, scan_region)
    points = _edge_points_in_band(gray, mask)
    if points.shape[0] < max(3, int(min_edge_points)):
        return None

    line = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01)
    vx, vy, x0, y0 = (float(line[index][0]) for index in range(4))
    span = math.hypot(vx, vy)
    if span <= 1e-6:
        return None
    direction_deg = math.degrees(math.atan2(vy / span, vx / span)) % 180.0
    return direction_deg, (x0, y0)


def _line_segment_from_fit(
    direction_deg: float,
    point_on_line: tuple[float, float],
    scan_line: ScanLine,
) -> tuple[tuple[float, float], tuple[float, float]]:
    half_length = 0.5 * float(
        np.hypot(
            float(scan_line.end[0] - scan_line.start[0]),
            float(scan_line.end[1] - scan_line.start[1]),
        )
    )
    if half_length < 1.0:
        half_length = 40.0
    angle_rad = math.radians(direction_deg)
    dx = math.cos(angle_rad) * half_length
    dy = math.sin(angle_rad) * half_length
    x0, y0 = point_on_line
    return (x0 - dx, y0 - dy), (x0 + dx, y0 + dy)


def _line_intersection(
    angle1_deg: float,
    point1: tuple[float, float],
    angle2_deg: float,
    point2: tuple[float, float],
) -> tuple[float, float] | None:
    angle1_rad = math.radians(angle1_deg)
    angle2_rad = math.radians(angle2_deg)
    d1 = (math.cos(angle1_rad), math.sin(angle1_rad))
    d2 = (math.cos(angle2_rad), math.sin(angle2_rad))
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-6:
        return None

    x1, y1 = point1
    x2, y2 = point2
    t = ((x2 - x1) * d2[1] - (y2 - y1) * d2[0]) / det
    return x1 + t * d1[0], y1 + t * d1[1]


def _angle_between_deg(
    direction1_deg: float,
    direction2_deg: float,
    *,
    angle_convention: Literal["acute", "directed"],
) -> float:
    delta = abs(float(direction1_deg) - float(direction2_deg)) % 180.0
    if angle_convention == "acute":
        return min(delta, 180.0 - delta)
    return delta


def measure_angle(
    bgr: np.ndarray,
    *,
    region1: ScanLine,
    region2_or_reference: ScanLine | float,
    angle_convention: Literal["acute", "directed"] = "acute",
    min_edge_points: int = 20,
    line_fitter: LineFitter = fit_line_in_region,
) -> Measurement | None:
    """
    Measure the angle between two fitted lines or one fitted line and a reference.

    When ``region2_or_reference`` is a ``float``, line 2 uses that fixed angle in
    degrees (0 = +x, image coordinates) and no second fit is performed. When it
    is a ``ScanLine``, line 2 is fit in that band. Returns ``None`` if a
    required fit fails.
    """
    if bgr is None or bgr.size == 0:
        return None

    fit1 = line_fitter(bgr, region1)
    if fit1 is None:
        return None
    direction1_deg, point1 = fit1

    if isinstance(region2_or_reference, (int, float)):
        direction2_deg = float(region2_or_reference) % 180.0
        point2 = point1
    else:
        fit2 = line_fitter(bgr, region2_or_reference)
        if fit2 is None:
            return None
        direction2_deg, point2 = fit2

    angle_deg = _angle_between_deg(
        direction1_deg,
        direction2_deg,
        angle_convention=angle_convention,
    )
    vertex = _line_intersection(direction1_deg, point1, direction2_deg, point2)
    anchor = vertex if vertex is not None else point1
    line1_start, line1_end = _line_segment_from_fit(direction1_deg, anchor, region1)
    if isinstance(region2_or_reference, (int, float)):
        line2_start, line2_end = _line_segment_from_fit(direction2_deg, anchor, region1)
    else:
        line2_start, line2_end = _line_segment_from_fit(
            direction2_deg, anchor, region2_or_reference
        )

    return Measurement(
        measure_type="angle",
        value=angle_deg,
        unit="deg",
        geometry=AngleMeasurementGeometry(
            line1_start=line1_start,
            line1_end=line1_end,
            line2_start=line2_start,
            line2_end=line2_end,
            vertex=vertex,
        ),
    )

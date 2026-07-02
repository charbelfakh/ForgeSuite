"""Shared Qt widgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QLabel

from core.blob_analysis import BlobInfo
from core.caliper import (
    AngleMeasurementGeometry,
    CircleMeasurementGeometry,
    DistanceMeasurementGeometry,
    Measurement,
    PositionMeasurementGeometry,
)
from core.export import colorize_heatmap
from core.object_detection import Detection
from core.template_matching import Match
from ui.pipeline.blob_overlay import neutral_background_for_blobs
from ui.pipeline.detection_overlay import (
    detection_xy_axes_display,
    neutral_background_for_detections,
    object_box_corners_display,
)
from ui.pipeline.display_mapping import (
    norm_bbox_to_display_rect,
    norm_point_to_display,
    pixel_point_to_display,
)
from ui.pipeline.template_overlay import (
    match_display_quad_norm,
    neutral_background_for_matches,
)
from ui.theme import ACCENT

AXIS_COLOR = QColor("#f0c040")
Y_AXIS_COLOR = QColor("#4fc3f7")
CENTER_FILL = QColor("#ffffff")
CENTER_OUTLINE = QColor("#1a1d24")

ResultKind = Literal[
    "empty",
    "heatmap",
    "image",
    "text",
    "blob_overlay",
    "match_overlay",
    "detection_overlay",
    "measurement_overlay",
]


@dataclass(frozen=True)
class DetectionOverlayData:
    image: np.ndarray | None
    detections: tuple[Detection, ...]
    count: int


@dataclass(frozen=True)
class MatchOverlayData:
    image: np.ndarray | None
    matches: tuple[Match, ...]
    count: int


@dataclass(frozen=True)
class BlobOverlayData:
    image: np.ndarray | None
    blobs: tuple[BlobInfo, ...]
    count: int


@dataclass(frozen=True)
class MeasurementOverlayData:
    image: np.ndarray | None
    measurement: Measurement


def heatmap_to_qimage(heatmap: np.ndarray) -> QImage:
    arr = np.squeeze(np.asarray(heatmap, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap for display, got shape {heatmap.shape!r}")
    bgr = colorize_heatmap(arr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(np.asarray(bgr), cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def _draw_blob_overlay(
    base_pix: QPixmap,
    *,
    image_width: int,
    image_height: int,
    blobs: Sequence[BlobInfo],
    count: int,
) -> QPixmap:
    overlay = QPixmap(base_pix)
    painter = QPainter(overlay)
    painter.setRenderHint(QPainter.Antialiasing)

    content_rect = (0.0, 0.0, float(base_pix.width()), float(base_pix.height()))
    accent = QColor(ACCENT)
    box_pen = QPen(accent, 2)
    painter.setPen(box_pen)
    painter.setBrush(Qt.NoBrush)

    for blob in blobs:
        x, y, w, h = norm_bbox_to_display_rect(
            blob.bbox_norm,
            image_width,
            image_height,
            content_rect,
        )
        painter.drawRect(int(round(x)), int(round(y)), int(round(w)), int(round(h)))
        cx, cy = norm_point_to_display(
            blob.centroid_norm[0],
            blob.centroid_norm[1],
            image_width,
            image_height,
            content_rect,
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(accent))
        painter.drawEllipse(int(round(cx)) - 3, int(round(cy)) - 3, 6, 6)
        painter.setPen(box_pen)
        painter.setBrush(Qt.NoBrush)

    label = f"Blobs: {count}"
    font = QFont(painter.font())
    font.setBold(True)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    text_w = metrics.horizontalAdvance(label) + 12
    text_h = metrics.height() + 8
    label_rect = QRect(8, 8, text_w, text_h)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(22, 26, 34, 190))
    painter.drawRoundedRect(label_rect, 4, 4)
    painter.setPen(QColor("#e8ecf2"))
    painter.drawText(label_rect, Qt.AlignCenter, label)
    painter.end()
    return overlay


def _draw_axis_arrowhead(
    painter: QPainter,
    *,
    tip: QPointF,
    center: QPointF,
    color: QColor,
    length: float = 9.0,
    spread_deg: float = 24.0,
) -> None:
    import math

    angle = math.atan2(tip.y() - center.y(), tip.x() - center.x())
    spread = math.radians(spread_deg)
    painter.setPen(QPen(color, 2))
    for sign in (1.0, -1.0):
        ax = tip.x() - length * math.cos(angle - sign * spread)
        ay = tip.y() - length * math.sin(angle - sign * spread)
        painter.drawLine(tip, QPointF(ax, ay))


def _draw_axis_segment(
    painter: QPainter,
    *,
    tail: tuple[float, float],
    tip: tuple[float, float],
    center: QPointF,
    color: QColor,
    show_arrow: bool = True,
) -> None:
    tail_point = QPointF(tail[0], tail[1])
    tip_point = QPointF(tip[0], tip[1])
    painter.setPen(QPen(color, 2))
    painter.setBrush(Qt.NoBrush)
    painter.drawLine(tail_point, tip_point)
    if show_arrow:
        _draw_axis_arrowhead(
            painter,
            tip=tip_point,
            center=center,
            color=color,
        )


def _draw_detection_center_and_xy_axes(
    painter: QPainter,
    *,
    center: tuple[float, float],
    xy_axes: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    show_arrows: bool = True,
) -> None:
    center_point = QPointF(center[0], center[1])
    painter.setPen(QPen(CENTER_OUTLINE, 1))
    painter.setBrush(QBrush(CENTER_FILL))
    painter.drawEllipse(center_point, 4.5, 4.5)

    _center, x_tail, x_tip, y_tail, y_tip = xy_axes
    _draw_axis_segment(
        painter,
        tail=x_tail,
        tip=x_tip,
        center=center_point,
        color=AXIS_COLOR,
        show_arrow=show_arrows,
    )
    _draw_axis_segment(
        painter,
        tail=y_tail,
        tip=y_tip,
        center=center_point,
        color=Y_AXIS_COLOR,
        show_arrow=show_arrows,
    )


def _draw_detection_overlay(
    base_pix: QPixmap,
    *,
    image_bgr: np.ndarray | None,
    image_width: int,
    image_height: int,
    detections: Sequence[Detection],
    count: int,
) -> QPixmap:
    overlay = QPixmap(base_pix)
    painter = QPainter(overlay)
    painter.setRenderHint(QPainter.Antialiasing)

    content_rect = (0.0, 0.0, float(base_pix.width()), float(base_pix.height()))
    accent = QColor(ACCENT)
    box_pen = QPen(accent, 2)
    painter.setPen(box_pen)
    painter.setBrush(Qt.NoBrush)

    font = QFont(painter.font())
    font.setPointSize(max(8, font.pointSize() - 1))
    painter.setFont(font)

    for item in detections:
        # Segment mask polygon (when present): translucent fill + outline.
        if item.mask_polygon and image_width > 0 and image_height > 0:
            mask_pts = [
                QPointF(
                    *norm_point_to_display(
                        px / image_width, py / image_height,
                        image_width, image_height, content_rect,
                    )
                )
                for px, py in item.mask_polygon
            ]
            if len(mask_pts) >= 3:
                fill = QColor(accent)
                fill.setAlpha(70)
                painter.setPen(QPen(accent, 2))
                painter.setBrush(fill)
                painter.drawPolygon(QPolygonF(mask_pts))

        corners = object_box_corners_display(
            image_bgr,
            item,
            image_width,
            image_height,
            content_rect,
        )
        polygon = QPolygonF([QPointF(x, y) for x, y in corners])
        painter.setPen(box_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPolygon(polygon)

        xy_axes = detection_xy_axes_display(
            image_bgr,
            item,
            image_width,
            image_height,
            content_rect,
        )
        _draw_detection_center_and_xy_axes(
            painter,
            center=xy_axes[0],
            xy_axes=xy_axes,
            show_arrows=True,
        )

        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        rect = QRect(
            int(round(min(xs))),
            int(round(min(ys))),
            int(round(max(xs) - min(xs))),
            int(round(max(ys) - min(ys))),
        )

        label = f"{item.class_name} {item.confidence:.2f}"
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(label) + 8
        text_h = metrics.height() + 4
        label_rect = QRect(rect.x(), max(0, rect.y() - text_h - 2), text_w, text_h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(22, 26, 34, 200))
        painter.drawRoundedRect(label_rect, 3, 3)
        painter.setPen(QColor("#e8ecf2"))
        painter.drawText(label_rect, Qt.AlignCenter, label)

    count_label = f"Detections: {count}"
    count_font = QFont(painter.font())
    count_font.setBold(True)
    painter.setFont(count_font)
    metrics = painter.fontMetrics()
    text_w = metrics.horizontalAdvance(count_label) + 12
    text_h = metrics.height() + 8
    count_rect = QRect(8, 8, text_w, text_h)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(22, 26, 34, 190))
    painter.drawRoundedRect(count_rect, 4, 4)
    painter.setPen(QColor("#e8ecf2"))
    painter.drawText(count_rect, Qt.AlignCenter, count_label)
    painter.end()
    return overlay


def _draw_match_overlay(
    base_pix: QPixmap,
    *,
    image_width: int,
    image_height: int,
    matches: Sequence[Match],
    count: int,
) -> QPixmap:
    overlay = QPixmap(base_pix)
    painter = QPainter(overlay)
    painter.setRenderHint(QPainter.Antialiasing)

    content_rect = (0.0, 0.0, float(base_pix.width()), float(base_pix.height()))
    accent = QColor(ACCENT)
    box_pen = QPen(accent, 2)
    painter.setPen(box_pen)
    painter.setBrush(Qt.NoBrush)

    for match in matches:
        quad_points = [
            norm_point_to_display(x_norm, y_norm, image_width, image_height, content_rect)
            for x_norm, y_norm in match_display_quad_norm(match)
        ]
        polygon = QPolygonF([QPointF(x, y) for x, y in quad_points])
        painter.drawPolygon(polygon)
        cx, cy = norm_point_to_display(
            match.centroid_norm[0],
            match.centroid_norm[1],
            image_width,
            image_height,
            content_rect,
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(accent))
        painter.drawEllipse(int(round(cx)) - 3, int(round(cy)) - 3, 6, 6)
        painter.setPen(box_pen)
        painter.setBrush(Qt.NoBrush)

    label = f"Matches: {count}"
    font = QFont(painter.font())
    font.setBold(True)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    text_w = metrics.horizontalAdvance(label) + 12
    text_h = metrics.height() + 8
    label_rect = QRect(8, 8, text_w, text_h)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(22, 26, 34, 190))
    painter.drawRoundedRect(label_rect, 4, 4)
    painter.setPen(QColor("#e8ecf2"))
    painter.drawText(label_rect, Qt.AlignCenter, label)
    painter.end()
    return overlay


def _scan_perpendicular_unit_vector(
    scan_start: tuple[float, float],
    scan_end: tuple[float, float],
) -> tuple[float, float] | None:
    """Unit vector perpendicular to scan_start→scan_end: (-dy, dx) / length."""
    dx = float(scan_end[0] - scan_start[0])
    dy = float(scan_end[1] - scan_start[1])
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return None
    return (-dy / length, dx / length)


def _perpendicular_line_in_image_bounds(
    scan_start: tuple[float, float],
    scan_end: tuple[float, float],
    through_point: tuple[float, float],
    image_width: int,
    image_height: int,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """
    Endpoints of the line through *through_point* perpendicular to scan_start→scan_end,
    clipped to the image rectangle [0, width) × [0, height).
    """
    if image_width <= 0 or image_height <= 0:
        return None

    perp = _scan_perpendicular_unit_vector(scan_start, scan_end)
    if perp is None:
        return None
    perp_x, perp_y = perp
    cx, cy = float(through_point[0]), float(through_point[1])
    max_x = float(max(image_width - 1, 0))
    max_y = float(max(image_height - 1, 0))

    hits: list[tuple[float, float]] = []
    if abs(perp_x) > 1e-9:
        for x_edge in (0.0, max_x):
            t = (x_edge - cx) / perp_x
            y = cy + t * perp_y
            if 0.0 <= y <= max_y:
                hits.append((x_edge, y))
    if abs(perp_y) > 1e-9:
        for y_edge in (0.0, max_y):
            t = (y_edge - cy) / perp_y
            x = cx + t * perp_x
            if 0.0 <= x <= max_x:
                hits.append((x, y_edge))

    if len(hits) < 2:
        return None

    best_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
    best_span = -1.0
    for index in range(len(hits)):
        for other in range(index + 1, len(hits)):
            span = math.hypot(hits[other][0] - hits[index][0], hits[other][1] - hits[index][1])
            if span > best_span:
                best_span = span
                best_pair = (hits[index], hits[other])
    return best_pair


def _draw_directed_scan_line(
    painter: QPainter,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: QColor,
) -> None:
    """Draw a dashed scan line with arrowhead at *end* and distinct endpoint markers."""
    scan_pen = QPen(color, 2, Qt.DashLine)
    painter.setPen(scan_pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawLine(QPointF(*start), QPointF(*end))

    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    length = math.hypot(dx, dy)
    if length > 1e-6:
        angle = math.atan2(dy, dx)
        arrow_len = 12.0
        wing_angle = math.radians(25.0)
        wing_pen = QPen(color, 2)
        painter.setPen(wing_pen)
        for offset in (math.pi - wing_angle, math.pi + wing_angle):
            wing_x = end[0] + arrow_len * math.cos(angle + offset)
            wing_y = end[1] + arrow_len * math.sin(angle + offset)
            painter.drawLine(QPointF(*end), QPointF(wing_x, wing_y))

    marker_pen = QPen(color, 2)
    painter.setPen(marker_pen)
    painter.setBrush(Qt.NoBrush)
    start_r = 5
    painter.drawEllipse(
        int(round(start[0])) - start_r,
        int(round(start[1])) - start_r,
        start_r * 2,
        start_r * 2,
    )
    painter.setBrush(QBrush(color))
    end_r = 4
    painter.drawEllipse(
        int(round(end[0])) - end_r,
        int(round(end[1])) - end_r,
        end_r * 2,
        end_r * 2,
    )


def _draw_measurement_overlay(
    base_pix: QPixmap,
    *,
    image_width: int,
    image_height: int,
    measurement: Measurement,
) -> QPixmap:
    overlay = QPixmap(base_pix)
    painter = QPainter(overlay)
    painter.setRenderHint(QPainter.Antialiasing)

    content_rect = (0.0, 0.0, float(base_pix.width()), float(base_pix.height()))
    geometry = measurement.geometry
    if isinstance(geometry, DistanceMeasurementGeometry):
        scan_start = pixel_point_to_display(
            geometry.scan_start[0], geometry.scan_start[1], image_width, image_height, content_rect
        )
        scan_end = pixel_point_to_display(
            geometry.scan_end[0], geometry.scan_end[1], image_width, image_height, content_rect
        )
        p1 = pixel_point_to_display(
            geometry.p1[0], geometry.p1[1], image_width, image_height, content_rect
        )
        p2 = pixel_point_to_display(
            geometry.p2[0], geometry.p2[1], image_width, image_height, content_rect
        )

        scan_pen = QPen(QColor("#7f8aa0"), 1, Qt.DashLine)
        measure_pen = QPen(QColor(ACCENT), 3)
        painter.setPen(scan_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(QPointF(*scan_start), QPointF(*scan_end))

        painter.setPen(measure_pen)
        painter.drawLine(QPointF(*p1), QPointF(*p2))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(ACCENT)))
        for point in (p1, p2):
            painter.drawEllipse(int(round(point[0])) - 4, int(round(point[1])) - 4, 8, 8)

        label = f"Distance: {measurement.value:.1f} {measurement.unit}"
    elif isinstance(geometry, AngleMeasurementGeometry):
        line1_start = pixel_point_to_display(
            geometry.line1_start[0],
            geometry.line1_start[1],
            image_width,
            image_height,
            content_rect,
        )
        line1_end = pixel_point_to_display(
            geometry.line1_end[0],
            geometry.line1_end[1],
            image_width,
            image_height,
            content_rect,
        )
        line2_start = pixel_point_to_display(
            geometry.line2_start[0],
            geometry.line2_start[1],
            image_width,
            image_height,
            content_rect,
        )
        line2_end = pixel_point_to_display(
            geometry.line2_end[0],
            geometry.line2_end[1],
            image_width,
            image_height,
            content_rect,
        )

        line_pen = QPen(QColor(ACCENT), 3)
        painter.setPen(line_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(QPointF(*line1_start), QPointF(*line1_end))
        painter.drawLine(QPointF(*line2_start), QPointF(*line2_end))

        if geometry.vertex is not None:
            vertex = pixel_point_to_display(
                geometry.vertex[0],
                geometry.vertex[1],
                image_width,
                image_height,
                content_rect,
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(ACCENT)))
            painter.drawEllipse(int(round(vertex[0])) - 5, int(round(vertex[1])) - 5, 10, 10)

            arc_radius = 28.0
            dir1 = math.degrees(
                math.atan2(line1_end[1] - line1_start[1], line1_end[0] - line1_start[0])
            )
            dir2 = math.degrees(
                math.atan2(line2_end[1] - line2_start[1], line2_end[0] - line2_start[0])
            )
            start_angle = min(dir1, dir2)
            span = abs(dir2 - dir1)
            if span > 180.0:
                span = 360.0 - span
            arc_rect = QRect(
                int(round(vertex[0] - arc_radius)),
                int(round(vertex[1] - arc_radius)),
                int(round(arc_radius * 2.0)),
                int(round(arc_radius * 2.0)),
            )
            painter.setPen(QPen(QColor("#f0c040"), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawArc(arc_rect, int(start_angle * 16), int(span * 16))

        label = f"Angle: {measurement.value:.1f} {measurement.unit}"
    elif isinstance(geometry, PositionMeasurementGeometry):
        scan_start = pixel_point_to_display(
            geometry.scan_start[0], geometry.scan_start[1], image_width, image_height, content_rect
        )
        scan_end = pixel_point_to_display(
            geometry.scan_end[0], geometry.scan_end[1], image_width, image_height, content_rect
        )
        edge_point = pixel_point_to_display(
            geometry.edge_point[0], geometry.edge_point[1], image_width, image_height, content_rect
        )

        scan_pen = QPen(QColor("#7f8aa0"), 1, Qt.DashLine)
        _draw_directed_scan_line(
            painter,
            scan_start,
            scan_end,
            color=scan_pen.color(),
        )

        edge_line = _perpendicular_line_in_image_bounds(
            geometry.scan_start,
            geometry.scan_end,
            geometry.edge_point,
            image_width,
            image_height,
        )
        if edge_line is not None:
            edge_start = pixel_point_to_display(
                edge_line[0][0], edge_line[0][1], image_width, image_height, content_rect
            )
            edge_end = pixel_point_to_display(
                edge_line[1][0], edge_line[1][1], image_width, image_height, content_rect
            )
            edge_pen = QPen(QColor(ACCENT), 3)
            painter.setPen(edge_pen)
            painter.drawLine(QPointF(*edge_start), QPointF(*edge_end))

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(ACCENT)))
        painter.drawEllipse(
            int(round(edge_point[0])) - 5,
            int(round(edge_point[1])) - 5,
            10,
            10,
        )

        label = f"Position: {measurement.value:.1f} {measurement.unit}"
    elif isinstance(geometry, CircleMeasurementGeometry):
        center = pixel_point_to_display(
            geometry.center[0], geometry.center[1], image_width, image_height, content_rect
        )
        edge = pixel_point_to_display(
            geometry.center[0] + geometry.radius, geometry.center[1],
            image_width, image_height, content_rect,
        )
        r_disp = abs(edge[0] - center[0])
        painter.setPen(QPen(QColor(ACCENT), 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(*center), r_disp, r_disp)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(ACCENT)))
        painter.drawEllipse(int(round(center[0])) - 4, int(round(center[1])) - 4, 8, 8)
        label = f"Diameter: {measurement.value:.1f} {measurement.unit}"
    else:
        label = f"{measurement.measure_type}: {measurement.value:.1f} {measurement.unit}"

    font = QFont(painter.font())
    font.setBold(True)
    painter.setFont(font)
    metrics = painter.fontMetrics()
    text_w = metrics.horizontalAdvance(label) + 12
    text_h = metrics.height() + 8
    label_rect = QRect(8, 8, text_w, text_h)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(22, 26, 34, 190))
    painter.drawRoundedRect(label_rect, 4, 4)
    painter.setPen(QColor("#e8ecf2"))
    painter.drawText(label_rect, Qt.AlignCenter, label)
    painter.end()
    return overlay


class ResultLabel(QLabel):
    _PLACEHOLDER = "Run the pipeline or click ▶ on a module"

    def __init__(self):
        super().__init__()
        self.setObjectName("ResultLabel")
        self._kind: ResultKind = "empty"
        self._heatmap: Optional[np.ndarray] = None
        self._image: Optional[np.ndarray] = None
        self._message: str = ""
        self._blob_overlay: Optional[BlobOverlayData] = None
        self._match_overlay: Optional[MatchOverlayData] = None
        self._detection_overlay: Optional[DetectionOverlayData] = None
        self._measurement_overlay: Optional[MeasurementOverlayData] = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(260, 260)
        self.setWordWrap(False)
        self._show_empty_state()

    def _show_empty_state(self) -> None:
        self.setPixmap(QPixmap())
        self.setText(self._PLACEHOLDER)
        self.setWordWrap(False)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setProperty("emptyState", True)
        self._refresh_empty_style()

    def _clear_empty_state(self) -> None:
        if not self.property("emptyState"):
            return
        self.setProperty("emptyState", False)
        self._refresh_empty_style()

    def _refresh_empty_style(self) -> None:
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self.update()

    def clear_result(self):
        self._kind = "empty"
        self._heatmap = None
        self._image = None
        self._message = ""
        self._blob_overlay = None
        self._match_overlay = None
        self._detection_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_heatmap(self, heatmap: np.ndarray):
        self._kind = "heatmap"
        self._heatmap = np.array(np.squeeze(heatmap), copy=True)
        self._image = None
        self._message = ""
        self._blob_overlay = None
        self._match_overlay = None
        self._detection_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_image(self, bgr: np.ndarray):
        self._kind = "image"
        self._image = np.array(bgr, copy=True)
        self._heatmap = None
        self._message = ""
        self._blob_overlay = None
        self._match_overlay = None
        self._detection_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_blob_overlay(
        self,
        image: np.ndarray | None,
        blobs: Sequence[BlobInfo],
        count: int,
    ):
        self._kind = "blob_overlay"
        self._blob_overlay = BlobOverlayData(
            image=None if image is None else np.array(image, copy=True),
            blobs=tuple(blobs),
            count=int(count),
        )
        self._heatmap = None
        self._image = None
        self._message = ""
        self._match_overlay = None
        self._detection_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_match_overlay(
        self,
        image: np.ndarray | None,
        matches: Sequence[Match],
        count: int,
    ):
        self._kind = "match_overlay"
        self._match_overlay = MatchOverlayData(
            image=None if image is None else np.array(image, copy=True),
            matches=tuple(matches),
            count=int(count),
        )
        self._heatmap = None
        self._image = None
        self._message = ""
        self._blob_overlay = None
        self._detection_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_detection_overlay(
        self,
        image: np.ndarray | None,
        detections: Sequence[Detection],
        count: int,
    ):
        self._kind = "detection_overlay"
        self._detection_overlay = DetectionOverlayData(
            image=None if image is None else np.array(image, copy=True),
            detections=tuple(detections),
            count=int(count),
        )
        self._heatmap = None
        self._image = None
        self._message = ""
        self._blob_overlay = None
        self._match_overlay = None
        QTimer.singleShot(0, self._render)

    def set_text(self, message: str):
        self._kind = "text"
        self._message = message
        self._heatmap = None
        self._image = None
        self._blob_overlay = None
        self._match_overlay = None
        self._measurement_overlay = None
        QTimer.singleShot(0, self._render)

    def set_measurement_overlay(
        self,
        image: np.ndarray | None,
        measurement: Measurement,
    ):
        self._kind = "measurement_overlay"
        self._measurement_overlay = MeasurementOverlayData(
            image=None if image is None else np.array(image, copy=True),
            measurement=measurement,
        )
        self._heatmap = None
        self._image = None
        self._message = ""
        self._blob_overlay = None
        self._match_overlay = None
        self._detection_overlay = None
        QTimer.singleShot(0, self._render)

    def _render(self):
        if self._kind == "empty":
            self._show_empty_state()
            return

        self._clear_empty_state()

        if self._kind == "text":
            self.setPixmap(QPixmap())
            self.setText(self._message)
            self.setWordWrap(True)
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return

        self.setText("")
        self.setWordWrap(False)
        if self._kind == "heatmap" and self._heatmap is not None:
            qimg = heatmap_to_qimage(self._heatmap)
            image_width, image_height = qimg.width(), qimg.height()
        elif self._kind == "image" and self._image is not None:
            qimg = bgr_to_qimage(self._image)
            image_width, image_height = qimg.width(), qimg.height()
        elif self._kind == "blob_overlay" and self._blob_overlay is not None:
            data = self._blob_overlay
            if data.image is not None:
                qimg = bgr_to_qimage(data.image)
            else:
                qimg = bgr_to_qimage(neutral_background_for_blobs(data.blobs))
            image_width, image_height = qimg.width(), qimg.height()
        elif self._kind == "match_overlay" and self._match_overlay is not None:
            data = self._match_overlay
            if data.image is not None:
                qimg = bgr_to_qimage(data.image)
            else:
                qimg = bgr_to_qimage(neutral_background_for_matches(data.matches))
            image_width, image_height = qimg.width(), qimg.height()
        elif self._kind == "detection_overlay" and self._detection_overlay is not None:
            data = self._detection_overlay
            if data.image is not None:
                qimg = bgr_to_qimage(data.image)
            else:
                qimg = bgr_to_qimage(neutral_background_for_detections(data.detections))
            image_width, image_height = qimg.width(), qimg.height()
        elif self._kind == "measurement_overlay" and self._measurement_overlay is not None:
            data = self._measurement_overlay
            if data.image is not None:
                qimg = bgr_to_qimage(data.image)
            else:
                qimg = bgr_to_qimage(np.full((200, 200, 3), 48, dtype=np.uint8))
            image_width, image_height = qimg.width(), qimg.height()
        else:
            self._show_empty_state()
            return

        target = self.contentsRect().size()
        if target.width() < 8 or target.height() < 8:
            target = self.size()
        pix = QPixmap.fromImage(qimg).scaled(
            target, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

        if self._kind == "blob_overlay" and self._blob_overlay is not None:
            pix = _draw_blob_overlay(
                pix,
                image_width=image_width,
                image_height=image_height,
                blobs=self._blob_overlay.blobs,
                count=self._blob_overlay.count,
            )
        elif self._kind == "match_overlay" and self._match_overlay is not None:
            pix = _draw_match_overlay(
                pix,
                image_width=image_width,
                image_height=image_height,
                matches=self._match_overlay.matches,
                count=self._match_overlay.count,
            )
        elif self._kind == "detection_overlay" and self._detection_overlay is not None:
            pix = _draw_detection_overlay(
                pix,
                image_bgr=data.image,
                image_width=image_width,
                image_height=image_height,
                detections=self._detection_overlay.detections,
                count=self._detection_overlay.count,
            )
        elif self._kind == "measurement_overlay" and self._measurement_overlay is not None:
            pix = _draw_measurement_overlay(
                pix,
                image_width=image_width,
                image_height=image_height,
                measurement=self._measurement_overlay.measurement,
            )

        self.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._kind in {
            "heatmap",
            "image",
            "blob_overlay",
            "match_overlay",
            "detection_overlay",
            "measurement_overlay",
        }:
            self._render()


# Backward-compatible alias
HeatmapLabel = ResultLabel

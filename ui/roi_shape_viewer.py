"""Interactive ROI picker with rectangle, circle, and free-hand shapes."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QFont, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import QWidget

from core.roi import (
    ROI_CIRCLE,
    ROI_FREEHAND,
    ROI_RECTANGLE,
    ROI_TYPES,
    normalize_roi_config,
)
from ui.image_viewer import np_bgr_to_qimage
from ui.theme import (
    VIEWER_BG,
    VIEWER_DRAG,
    VIEWER_PLACEHOLDER,
    VIEWER_ROI,
    VIEWER_ROI_SELECTED,
    VIEWER_ZOOM_TEXT,
)
from core.viewer_geometry import ViewTransform

_AXIS_X_COLOR = VIEWER_ROI_SELECTED
_AXIS_Y_COLOR = VIEWER_DRAG
_ORIGIN_COLOR = VIEWER_ROI
_HANDLE_RADIUS = 7.0
_MIN_DRAG_PX = 5.0
_MIN_FREEHAND_POINTS = 3


def _rotate_point(x: float, y: float, cx: float, cy: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = x - cx
    dy = y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


class RoiShapeViewer(QWidget):
    """Image viewer for picking and editing ROI shapes."""

    roi_changed = Signal(dict)
    roi_committed = Signal(dict)
    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 480)
        self.setFocusPolicy(Qt.StrongFocus)
        self._bgr: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._panning = False
        self._space_pressed = False
        self._pan_anchor = QPointF()
        self._pan_origin = QPointF()
        self._roi_type = ROI_RECTANGLE
        self._config: dict[str, Any] = normalize_roi_config({"roi_type": ROI_RECTANGLE})
        self._suppress_commit = False

        self._interaction: str | None = None
        self._drag_start = QPointF()
        self._drag_anchor = QPointF()
        self._drag_angle_start = 0.0
        self._resize_rotation = 0.0
        self._resize_opposite = QPointF()
        self._stroke_img: list[QPointF] = []
        self._has_shape = False

        QShortcut(QKeySequence("F"), self, activated=self.fit_view)

    def _img_size(self) -> tuple[int, int]:
        return (self._qimage.width(), self._qimage.height()) if self._qimage else (1, 1)

    def _transform(self) -> ViewTransform:
        iw, ih = self._img_size()
        return ViewTransform(
            image_width=float(iw),
            image_height=float(ih),
            widget_width=float(self.width()),
            widget_height=float(self.height()),
            zoom=self._zoom,
            pan_x=self._pan.x(),
            pan_y=self._pan.y(),
        )

    def set_image(self, bgr: np.ndarray) -> None:
        self._bgr = bgr
        self._qimage = np_bgr_to_qimage(bgr)
        self._stroke_img = []
        self.fit_view()
        self._refresh_has_shape()
        self.update()

    def roi_type(self) -> str:
        return self._roi_type

    def set_roi_type(self, roi_type: str) -> None:
        if roi_type not in ROI_TYPES:
            roi_type = ROI_RECTANGLE
        if roi_type == self._roi_type:
            return
        self._roi_type = roi_type
        self._interaction = None
        self._stroke_img = []
        self._config = normalize_roi_config({"roi_type": roi_type})
        self._refresh_has_shape()
        self._emit_changed()
        self.update()

    def set_roi_config(self, config: dict[str, Any]) -> None:
        self._suppress_commit = True
        self._config = normalize_roi_config(config)
        self._roi_type = self._config["roi_type"]
        self._stroke_img = []
        self._interaction = None
        self._refresh_has_shape()
        self._emit_changed()
        self._suppress_commit = False
        self.update()

    def roi_config(self) -> dict[str, Any]:
        return dict(self._config)

    def _refresh_has_shape(self) -> None:
        cfg = normalize_roi_config(self._config)
        if cfg["roi_type"] == ROI_FREEHAND:
            self._has_shape = len(cfg.get("points") or []) >= _MIN_FREEHAND_POINTS
        elif cfg["roi_type"] == ROI_CIRCLE:
            self._has_shape = float(cfg.get("radius", 0.0)) > 1e-4
        else:
            self._has_shape = (
                float(cfg.get("width", 0.0)) > 1e-4 and float(cfg.get("height", 0.0)) > 1e-4
            )

    def fit_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _image_to_widget(self, point: QPointF) -> QPointF:
        transform = self._transform()
        wx, wy = transform.image_to_widget(point.x(), point.y())
        return QPointF(wx, wy)

    def _widget_to_image(self, pos: QPointF) -> QPointF:
        transform = self._transform()
        ix, iy = transform.widget_to_image(pos.x(), pos.y())
        return QPointF(ix, iy)

    def _norm_point(self, image_point: QPointF) -> tuple[float, float]:
        iw, ih = self._img_size()
        return image_point.x() / iw, image_point.y() / ih

    def _image_point_from_norm(self, x: float, y: float) -> QPointF:
        iw, ih = self._img_size()
        return QPointF(x * iw, y * ih)

    def _rect_corners_image(self) -> list[QPointF]:
        cfg = normalize_roi_config(self._config)
        iw, ih = self._img_size()
        cx = cfg["center_x"] * iw
        cy = cfg["center_y"] * ih
        hw = cfg["width"] * iw / 2.0
        hh = cfg["height"] * ih / 2.0
        angle = cfg["rotation_deg"]
        corners = [
            QPointF(-hw, -hh),
            QPointF(hw, -hh),
            QPointF(hw, hh),
            QPointF(-hw, hh),
        ]
        return [
            QPointF(*_rotate_point(cx + p.x(), cy + p.y(), cx, cy, angle))
            for p in corners
        ]

    def _rotation_handle_image(self) -> QPointF:
        cfg = normalize_roi_config(self._config)
        iw, ih = self._img_size()
        cx = cfg["center_x"] * iw
        cy = cfg["center_y"] * ih
        if cfg["roi_type"] == ROI_CIRCLE:
            offset = cfg["radius"] * min(iw, ih) + 24.0
        else:
            offset = cfg["height"] * ih / 2.0 + 24.0
        local_top = QPointF(0.0, -offset)
        tx, ty = _rotate_point(
            cx + local_top.x(),
            cy + local_top.y(),
            cx,
            cy,
            cfg["rotation_deg"],
        )
        return QPointF(tx, ty)

    def _circle_radius_handle_image(self) -> QPointF:
        cfg = normalize_roi_config(self._config)
        iw, ih = self._img_size()
        cx = cfg["center_x"] * iw
        cy = cfg["center_y"] * ih
        r = cfg["radius"] * min(iw, ih)
        tx, ty = _rotate_point(cx + r, cy, cx, cy, cfg["rotation_deg"])
        return QPointF(tx, ty)

    def _distance(self, a: QPointF, b: QPointF) -> float:
        return math.hypot(a.x() - b.x(), a.y() - b.y())

    def _hit_handle(self, pos: QPointF, center: QPointF, radius: float = _HANDLE_RADIUS) -> bool:
        return self._distance(pos, center) <= radius + 2.0

    def _hit_corner_index(self, image_pos: QPointF, corners: list[QPointF]) -> int | None:
        for index, corner in enumerate(corners):
            if self._hit_handle(image_pos, corner):
                return index
        return None

    def _point_in_polygon(self, point: QPointF, polygon: list[QPointF]) -> bool:
        if len(polygon) < 3:
            return False
        inside = False
        j = len(polygon) - 1
        for i in range(len(polygon)):
            pi = polygon[i]
            pj = polygon[j]
            if ((pi.y() > point.y()) != (pj.y() > point.y())) and (
                point.x()
                < (pj.x() - pi.x()) * (point.y() - pi.y()) / (pj.y() - pi.y() + 1e-9) + pi.x()
            ):
                inside = not inside
            j = i
        return inside

    def _emit_changed(self) -> None:
        self._config = normalize_roi_config(self._config)
        self._refresh_has_shape()
        self.roi_changed.emit(dict(self._config))

    def _commit(self) -> None:
        self._emit_changed()
        if not self._suppress_commit:
            self.roi_committed.emit(dict(self._config))

    def _set_rectangle_from_drag(self, start: QPointF, end: QPointF, *, commit: bool) -> None:
        iw, ih = self._img_size()
        rect = QRectF(start, end).normalized()
        if rect.width() < _MIN_DRAG_PX or rect.height() < _MIN_DRAG_PX:
            return
        self._config = {
            "roi_type": ROI_RECTANGLE,
            "center_x": (rect.center().x()) / iw,
            "center_y": (rect.center().y()) / ih,
            "width": rect.width() / iw,
            "height": rect.height() / ih,
            "rotation_deg": float(self._config.get("rotation_deg", 0.0)),
            "keep_mode": self._config.get("keep_mode"),
        }
        if commit:
            self._commit()
        else:
            self._emit_changed()

    def _set_circle_from_drag(self, center: QPointF, edge: QPointF, *, commit: bool) -> None:
        iw, ih = self._img_size()
        radius_px = self._distance(center, edge)
        if radius_px < _MIN_DRAG_PX:
            return
        scale = float(min(iw, ih))
        self._config = {
            "roi_type": ROI_CIRCLE,
            "center_x": center.x() / iw,
            "center_y": center.y() / ih,
            "radius": radius_px / scale,
            "rotation_deg": float(self._config.get("rotation_deg", 0.0)),
            "keep_mode": self._config.get("keep_mode"),
        }
        if commit:
            self._commit()
        else:
            self._emit_changed()

    def _resize_rectangle_corner(self, image_pos: QPointF) -> None:
        opposite = self._resize_opposite
        cx = (opposite.x() + image_pos.x()) / 2.0
        cy = (opposite.y() + image_pos.y()) / 2.0
        vx = image_pos.x() - cx
        vy = image_pos.y() - cy
        rad = math.radians(-self._resize_rotation)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        local_x = vx * cos_a - vy * sin_a
        local_y = vx * sin_a + vy * cos_a
        hw = max(abs(local_x), _MIN_DRAG_PX / 2.0)
        hh = max(abs(local_y), _MIN_DRAG_PX / 2.0)
        iw, ih = self._img_size()
        self._config = {
            "roi_type": ROI_RECTANGLE,
            "center_x": cx / iw,
            "center_y": cy / ih,
            "width": (2.0 * hw) / iw,
            "height": (2.0 * hh) / ih,
            "rotation_deg": self._resize_rotation,
        }
        self._emit_changed()

    def _resize_circle_radius(self, image_pos: QPointF) -> None:
        cfg = normalize_roi_config(self._config)
        iw, ih = self._img_size()
        cx = cfg["center_x"] * iw
        cy = cfg["center_y"] * ih
        radius_px = self._distance(image_pos, QPointF(cx, cy))
        if radius_px < _MIN_DRAG_PX:
            return
        scale = float(min(iw, ih))
        self._config = {
            "roi_type": ROI_CIRCLE,
            "center_x": cfg["center_x"],
            "center_y": cfg["center_y"],
            "radius": radius_px / scale,
            "rotation_deg": cfg["rotation_deg"],
            "keep_mode": cfg.get("keep_mode"),
        }
        self._emit_changed()

    def _draw_axes(self, painter: QPainter, transform: ViewTransform) -> None:
        origin = self._image_to_widget(QPointF(0.0, 0.0))
        axis_len = min(80.0, max(40.0, min(self.width(), self.height()) * 0.12))
        x_end = self._image_to_widget(QPointF(axis_len / max(transform.scale, 1e-6), 0.0))
        y_end = self._image_to_widget(QPointF(0.0, axis_len / max(transform.scale, 1e-6)))

        painter.setPen(QPen(_AXIS_X_COLOR, 2))
        painter.drawLine(origin, x_end)
        painter.drawText(x_end + QPointF(4, 4), "X")

        painter.setPen(QPen(_AXIS_Y_COLOR, 2))
        painter.drawLine(origin, y_end)
        painter.drawText(y_end + QPointF(4, 4), "Y")

        painter.setPen(QPen(_ORIGIN_COLOR, 2))
        painter.drawEllipse(origin, 3, 3)
        painter.drawText(origin + QPointF(6, -6), "(0, 0)")

    def _draw_local_axes(self, painter: QPainter, transform: ViewTransform) -> None:
        cfg = normalize_roi_config(self._config)
        if cfg["roi_type"] not in (ROI_RECTANGLE, ROI_CIRCLE) or not self._has_shape:
            return
        iw, ih = self._img_size()
        cx = cfg["center_x"] * iw
        cy = cfg["center_y"] * ih
        if cfg["roi_type"] == ROI_CIRCLE:
            axis_len = cfg["radius"] * min(iw, ih) * 0.7
        else:
            axis_len = min(cfg["width"], cfg["height"]) * min(iw, ih) * 0.35
        angle = cfg["rotation_deg"]
        center_w = self._image_to_widget(QPointF(cx, cy))
        x_tip = self._image_to_widget(
            QPointF(*_rotate_point(cx + axis_len, cy, cx, cy, angle))
        )
        y_tip = self._image_to_widget(
            QPointF(*_rotate_point(cx, cy + axis_len, cx, cy, angle))
        )

        painter.setPen(QPen(_AXIS_X_COLOR, 2, Qt.DashLine))
        painter.drawLine(center_w, x_tip)
        painter.drawText(x_tip + QPointF(4, 4), "x")

        painter.setPen(QPen(_AXIS_Y_COLOR, 2, Qt.DashLine))
        painter.drawLine(center_w, y_tip)
        painter.drawText(y_tip + QPointF(4, 4), "y")

        painter.setPen(QPen(_ORIGIN_COLOR, 2))
        painter.setBrush(QBrush(_ORIGIN_COLOR))
        painter.drawEllipse(center_w, 4, 4)
        painter.setBrush(Qt.NoBrush)
        painter.drawText(
            center_w + QPointF(8, -8),
            f"({int(round(cx))}, {int(round(cy))})",
        )

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), VIEWER_BG)
        if self._qimage is None:
            painter.setPen(VIEWER_PLACEHOLDER)
            painter.drawText(self.rect(), Qt.AlignCenter, "No image loaded")
            return

        transform = self._transform()
        iw, ih = self._img_size()
        ox, oy = transform.offset
        dw, dh = iw * transform.scale, ih * transform.scale
        painter.drawImage(QRectF(ox, oy, dw, dh), self._qimage)

        self._draw_axes(painter, transform)

        cfg = normalize_roi_config(self._config)
        roi_type = cfg["roi_type"]

        if roi_type == ROI_FREEHAND:
            points = [
                self._image_point_from_norm(x, y) for x, y in (cfg.get("points") or [])
            ]
            if self._stroke_img:
                points = list(self._stroke_img)
            if len(points) >= 2:
                widget_pts = [self._image_to_widget(p) for p in points]
                pen = QPen(
                    VIEWER_DRAG if self._stroke_img else VIEWER_ROI,
                    2,
                    Qt.DashLine if self._stroke_img else Qt.SolidLine,
                )
                painter.setPen(pen)
                painter.drawPolyline(QPolygonF(widget_pts))
                if len(points) >= 3 and not self._stroke_img:
                    painter.drawLine(widget_pts[-1], widget_pts[0])
        elif roi_type == ROI_CIRCLE and self._has_shape:
            cx = cfg["center_x"] * iw
            cy = cfg["center_y"] * ih
            r = cfg["radius"] * min(iw, ih)
            center_w = self._image_to_widget(QPointF(cx, cy))
            edge_w = self._image_to_widget(self._circle_radius_handle_image())
            radius_w = self._distance(center_w, edge_w)
            painter.setPen(QPen(VIEWER_ROI, 2))
            painter.drawEllipse(center_w, radius_w, radius_w)
            painter.setPen(QPen(VIEWER_DRAG, 2))
            painter.drawLine(center_w, edge_w)
            painter.setBrush(QBrush(VIEWER_ROI_SELECTED))
            painter.drawEllipse(edge_w, 5, 5)
            painter.setBrush(Qt.NoBrush)
            rotate_handle = self._image_to_widget(self._rotation_handle_image())
            painter.setPen(QPen(VIEWER_DRAG, 2))
            painter.drawEllipse(rotate_handle, 5, 5)
            painter.drawText(rotate_handle + QPointF(6, -6), "⟳")
            self._draw_local_axes(painter, transform)
            painter.setPen(QPen(_ORIGIN_COLOR, 2))
            painter.setBrush(QBrush(_ORIGIN_COLOR))
            painter.drawEllipse(center_w, 4, 4)
            painter.setBrush(Qt.NoBrush)
            painter.drawText(center_w + QPointF(8, -8), f"({int(round(cx))}, {int(round(cy))})")
        elif roi_type == ROI_RECTANGLE and self._has_shape:
            corners = self._rect_corners_image()
            widget_corners = [self._image_to_widget(p) for p in corners]
            painter.setPen(QPen(VIEWER_ROI, 2))
            painter.drawPolygon(QPolygonF(widget_corners))
            for corner in widget_corners:
                painter.setBrush(QBrush(VIEWER_ROI_SELECTED))
                painter.drawEllipse(corner, 5, 5)
                painter.setBrush(Qt.NoBrush)
            rotate_handle = self._image_to_widget(self._rotation_handle_image())
            painter.setPen(QPen(VIEWER_DRAG, 2))
            painter.drawEllipse(rotate_handle, 5, 5)
            painter.drawText(rotate_handle + QPointF(6, -6), "⟳")
            self._draw_local_axes(painter, transform)
        elif self._interaction == "draw" and self._drag_anchor != self._drag_start:
            start_w = self._image_to_widget(self._drag_anchor)
            end_w = self._image_to_widget(self._drag_start)
            painter.setPen(QPen(VIEWER_DRAG, 1, Qt.DashLine))
            if roi_type == ROI_CIRCLE:
                radius = self._distance(start_w, end_w)
                painter.drawEllipse(start_w, radius, radius)
            else:
                painter.drawRect(QRectF(start_w, end_w).normalized())

        painter.setPen(VIEWER_ZOOM_TEXT)
        painter.setFont(QFont(painter.font().family(), 9))
        painter.drawText(
            self.rect().adjusted(0, 0, -8, -8),
            Qt.AlignBottom | Qt.AlignRight,
            f"{self._zoom * 100:.0f}%",
        )

    def wheelEvent(self, event) -> None:
        if self._qimage is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        pos = event.position()
        updated = self._transform().zoom_at(pos.x(), pos.y(), self._zoom * factor)
        self._zoom = updated.zoom
        self._pan = QPointF(updated.pan_x, updated.pan_y)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _start_pan(self, pos: QPointF) -> None:
        self._panning = True
        self._pan_anchor = pos
        self._pan_origin = QPointF(self._pan)

    def _update_pan(self, pos: QPointF) -> None:
        if not self._panning:
            return
        self._pan = self._pan_origin + (pos - self._pan_anchor)
        self.update()

    def _stop_pan(self) -> None:
        self._panning = False

    def mousePressEvent(self, event) -> None:
        if self._qimage is None:
            return
        pos = event.position()
        button = event.button()
        image_pos = self._widget_to_image(pos)

        if button == Qt.MiddleButton or (button == Qt.LeftButton and self._space_pressed):
            self._start_pan(pos)
            return
        if button != Qt.LeftButton:
            return

        cfg = normalize_roi_config(self._config)
        roi_type = cfg["roi_type"]

        if roi_type == ROI_FREEHAND:
            self._interaction = "freehand"
            self._stroke_img = [image_pos]
            self.setFocus()
            self.update()
            return

        if roi_type == ROI_RECTANGLE and self._has_shape:
            corners = self._rect_corners_image()
            rotate_handle = self._rotation_handle_image()
            if self._hit_handle(image_pos, rotate_handle):
                self._interaction = "rotate"
                iw, ih = self._img_size()
                cx = cfg["center_x"] * iw
                cy = cfg["center_y"] * ih
                self._drag_angle_start = math.degrees(
                    math.atan2(image_pos.y() - cy, image_pos.x() - cx)
                ) - cfg["rotation_deg"]
                self.setFocus()
                return
            corner_index = self._hit_corner_index(image_pos, corners)
            if corner_index is not None:
                self._interaction = "resize"
                self._resize_rotation = float(cfg["rotation_deg"])
                self._resize_opposite = corners[(corner_index + 2) % 4]
                self.setFocus()
                return
            if self._point_in_polygon(image_pos, corners):
                self._interaction = "move"
                self._drag_anchor = image_pos
                self.setFocus()
                return

        if roi_type == ROI_CIRCLE and self._has_shape:
            iw, ih = self._img_size()
            cx = cfg["center_x"] * iw
            cy = cfg["center_y"] * ih
            center = QPointF(cx, cy)
            r = cfg["radius"] * min(iw, ih)
            dist = self._distance(image_pos, center)
            edge_tol = 10.0 / max(self._transform().scale, 1e-6)
            rotate_handle = self._rotation_handle_image()
            if self._hit_handle(image_pos, rotate_handle):
                self._interaction = "rotate"
                self._drag_angle_start = math.degrees(
                    math.atan2(image_pos.y() - cy, image_pos.x() - cx)
                ) - cfg["rotation_deg"]
                self.setFocus()
                return
            if self._hit_handle(image_pos, self._circle_radius_handle_image()) or abs(dist - r) <= edge_tol:
                self._interaction = "resize"
                self.setFocus()
                return
            if dist <= r * 0.85:
                self._interaction = "move"
                self._drag_anchor = image_pos
                self.setFocus()
                return

        self._interaction = "draw"
        self._drag_anchor = image_pos
        self._drag_start = image_pos
        self.setFocus()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._panning:
            self._update_pan(pos)
            return
        if self._interaction is None:
            return

        image_pos = self._widget_to_image(pos)
        cfg = normalize_roi_config(self._config)

        if self._interaction == "freehand":
            if self._stroke_img:
                last = self._stroke_img[-1]
                if self._distance(last, image_pos) >= 3.0:
                    self._stroke_img.append(image_pos)
                    self.update()
            return

        if self._interaction == "draw":
            self._drag_start = image_pos
            self.update()
            return

        if self._interaction == "move":
            delta = image_pos - self._drag_anchor
            iw, ih = self._img_size()
            self._config["center_x"] = float(cfg["center_x"]) + delta.x() / iw
            self._config["center_y"] = float(cfg["center_y"]) + delta.y() / ih
            self._drag_anchor = image_pos
            self._emit_changed()
            self.update()
            return

        if self._interaction == "resize":
            if cfg["roi_type"] == ROI_CIRCLE:
                self._resize_circle_radius(image_pos)
            else:
                self._resize_rectangle_corner(image_pos)
            self.update()
            return

        if self._interaction == "rotate" and cfg["roi_type"] in (ROI_RECTANGLE, ROI_CIRCLE):
            iw, ih = self._img_size()
            cx = cfg["center_x"] * iw
            cy = cfg["center_y"] * ih
            angle = math.degrees(math.atan2(image_pos.y() - cy, image_pos.x() - cx))
            self._config["rotation_deg"] = angle - self._drag_angle_start
            self._emit_changed()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._stop_pan()
            return
        if self._interaction is None:
            return

        image_pos = self._widget_to_image(event.position())
        cfg = normalize_roi_config(self._config)
        interaction = self._interaction

        if interaction == "freehand" and event.button() == Qt.LeftButton:
            self._interaction = None
            if len(self._stroke_img) >= _MIN_FREEHAND_POINTS:
                points = [self._norm_point(p) for p in self._stroke_img]
                self._config = {
                    "roi_type": ROI_FREEHAND,
                    "points": points,
                    "keep_mode": self._config.get("keep_mode"),
                }
                self._stroke_img = []
                self._commit()
            else:
                self._stroke_img = []
            self.update()
            return

        if interaction == "draw" and event.button() == Qt.LeftButton:
            self._interaction = None
            if cfg["roi_type"] == ROI_CIRCLE:
                self._set_circle_from_drag(self._drag_anchor, image_pos, commit=True)
            else:
                self._set_rectangle_from_drag(self._drag_anchor, image_pos, commit=True)
            self.update()
            return

        if interaction in {"move", "rotate", "resize"} and event.button() == Qt.LeftButton:
            self._interaction = None
            self._commit()
            return

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            event.accept()
            return
        if event.key() == Qt.Key_Escape:
            self._interaction = None
            self._stroke_img = []
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pressed = False
            event.accept()
            return
        super().keyReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update()

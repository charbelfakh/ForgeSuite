"""Image viewer with free-hand (lasso) polygon picking for template patterns."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import QWidget

from core.viewer_geometry import ViewTransform
from ui.image_viewer import np_bgr_to_qimage
from ui.theme import (
    VIEWER_BG,
    VIEWER_DRAG,
    VIEWER_PLACEHOLDER,
    VIEWER_ROI,
    VIEWER_ZOOM_TEXT,
)


class FreehandViewer(QWidget):
    zoom_changed = Signal(float)

    _MIN_SAMPLE_PX = 3.0
    _MIN_POINTS = 3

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
        self._pick_mode = False
        self._pick_callback: Optional[Callable[[list[tuple[float, float]]], None]] = None
        self._drawing = False
        self._stroke_img: list[QPointF] = []
        self._overlay_img: list[QPointF] = []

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
        self._overlay_img = []
        self.fit_view()
        self.update()

    def start_freehand_pick(
        self,
        callback: Callable[[list[tuple[float, float]]], None],
        *,
        initial_norm: list[tuple[float, float]] | None = None,
    ) -> None:
        self._pick_mode = True
        self._pick_callback = callback
        self._stroke_img = []
        self._overlay_img = []
        if initial_norm:
            iw, ih = self._img_size()
            self._overlay_img = [
                QPointF(x * iw, y * ih) for x, y in initial_norm
            ]
        self.setCursor(Qt.CrossCursor)
        self.setFocus()
        self.update()

    def clear_overlay(self) -> None:
        self._stroke_img = []
        self._overlay_img = []
        self.update()

    def fit_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _image_point_to_norm(self, point: QPointF) -> tuple[float, float]:
        iw, ih = self._img_size()
        return point.x() / iw, point.y() / ih

    def _finish_pick(self, points_norm: list[tuple[float, float]]) -> None:
        callback = self._pick_callback
        self._pick_mode = False
        self._pick_callback = None
        self._drawing = False
        self.unsetCursor()
        if callback is not None:
            callback(points_norm)

    def _image_points_to_norm(self, points: list[QPointF]) -> list[tuple[float, float]]:
        return [self._image_point_to_norm(point) for point in points]

    def _close_stroke(self) -> None:
        if len(self._stroke_img) < self._MIN_POINTS:
            self._stroke_img = []
            self.update()
            return
        points_norm = self._image_points_to_norm(self._stroke_img)
        self._overlay_img = list(self._stroke_img)
        self._stroke_img = []
        self._finish_pick(points_norm)

    def _image_point_to_widget(self, point: QPointF) -> QPointF:
        transform = self._transform()
        wx, wy = transform.image_to_widget(point.x(), point.y())
        return QPointF(wx, wy)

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

        def draw_polygon(points: list[QPointF], *, dashed: bool) -> None:
            if len(points) < 2:
                return
            widget_pts = [self._image_point_to_widget(point) for point in points]
            pen = QPen(VIEWER_ROI if not dashed else VIEWER_DRAG, 2)
            if dashed:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF(widget_pts))
            if len(points) >= 3 and not dashed:
                painter.drawLine(widget_pts[-1], widget_pts[0])

        draw_polygon(self._overlay_img, dashed=False)
        draw_polygon(self._stroke_img, dashed=True)

        painter.setPen(VIEWER_ZOOM_TEXT)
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

    def _append_stroke_point(self, image_point: QPointF) -> None:
        if self._stroke_img:
            last = self._stroke_img[-1]
            dist = math.hypot(
                image_point.x() - last.x(),
                image_point.y() - last.y(),
            )
            if dist < self._MIN_SAMPLE_PX:
                return
        self._stroke_img.append(image_point)
        self.update()

    def mousePressEvent(self, event) -> None:
        if self._qimage is None:
            return
        pos = event.position()
        button = event.button()

        if button == Qt.MiddleButton or (button == Qt.LeftButton and self._space_pressed):
            self._start_pan(pos)
            return

        if not self._pick_mode or button != Qt.LeftButton:
            return

        transform = self._transform()
        ix, iy = transform.widget_to_image(pos.x(), pos.y())
        self._drawing = True
        self._stroke_img = [QPointF(ix, iy)]
        self.setFocus()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._panning:
            self._update_pan(pos)
            return
        if not self._drawing:
            return
        transform = self._transform()
        ix, iy = transform.widget_to_image(pos.x(), pos.y())
        self._append_stroke_point(QPointF(ix, iy))

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._stop_pan()
            return
        if not self._drawing or event.button() != Qt.LeftButton:
            return
        self._drawing = False
        self._close_stroke()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            event.accept()
            return
        if event.key() == Qt.Key_Escape and self._pick_mode:
            self._drawing = False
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

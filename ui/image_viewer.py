"""Image viewer widget with ROI drawing (used by crop ROI picker dialogs)."""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QMenu, QWidget

from core import NormRect
from core.viewer_geometry import (
    NormRect as ViewerNormRect,
)
from core.viewer_geometry import (
    ViewTransform,
    delete_roi_at_index,
    hit_test_roi_index,
)
from core.viewer_undo import RoiUndoStack
from ui.theme import (
    VIEWER_BG,
    VIEWER_DRAG,
    VIEWER_PLACEHOLDER,
    VIEWER_ROI,
    VIEWER_ROI_SELECTED,
    VIEWER_ZOOM_TEXT,
)


def np_bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


class ImageViewer(QWidget):
    zoom_changed = Signal(float)

    _MIN_DRAG_PX = 5

    def __init__(self, *, compact: bool = False):
        super().__init__()
        min_size = 280 if compact else 480
        self.setMinimumSize(min_size, min_size)
        self.setFocusPolicy(Qt.StrongFocus)
        self._bgr: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._rois: list[QRectF] = []
        self._selected_index = -1
        self._undo = RoiUndoStack()
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._dragging = False
        self._drag_img: Optional[QRectF] = None
        self._drag_start = QPointF()
        self._panning = False
        self._space_pressed = False
        self._pan_anchor = QPointF()
        self._pan_origin = QPointF()
        self._pick_mode = False
        self._pick_callback: Optional[Callable[[NormRect], None]] = None

        QShortcut(QKeySequence("F"), self, activated=self.fit_view)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_last)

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

    def _rois_norm_objects(self) -> list[ViewerNormRect]:
        return [ViewerNormRect(r.x(), r.y(), r.width(), r.height()) for r in self._rois]

    def _apply_norm_rois(self, rois: list[ViewerNormRect]) -> None:
        self._rois = [QRectF(r.x, r.y, r.width, r.height) for r in rois]

    def _record_undo(self) -> None:
        self._undo.push_snapshot(self._rois_norm_objects())

    def set_image(self, bgr: np.ndarray):
        self._bgr = bgr
        self._qimage = np_bgr_to_qimage(bgr)
        self._undo.clear()
        self._selected_index = -1
        self.fit_view()
        self.update()

    def bgr(self) -> Optional[np.ndarray]:
        return self._bgr

    def set_rois(self, rois_norm: list[QRectF]):
        self._rois = list(rois_norm)
        self._selected_index = -1
        self.update()

    def clear_rois(self):
        if not self._rois:
            return
        self._record_undo()
        self._rois = []
        self._selected_index = -1
        self.update()

    def rois_norm(self) -> list[QRectF]:
        return list(self._rois)

    def start_roi_pick(self, callback: Callable[[NormRect], None]):
        self._pick_mode = True
        self._pick_callback = callback
        self.setCursor(Qt.CrossCursor)
        self.setFocus()

    def _finish_roi_pick(self, norm_rect: NormRect):
        callback = self._pick_callback
        self._pick_mode = False
        self._pick_callback = None
        self.unsetCursor()
        if callback is not None:
            callback(norm_rect)

    def fit_view(self):
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def undo_last(self):
        restored = self._undo.undo()
        if restored is None:
            return
        self._apply_norm_rois(restored)
        self._selected_index = -1
        self.update()

    def _delete_roi_at(self, index: int):
        if index < 0 or index >= len(self._rois):
            return
        self._record_undo()
        self._apply_norm_rois(delete_roi_at_index(self._rois_norm_objects(), index))
        self._selected_index = -1
        self.update()

    def _delete_selected_roi(self):
        if self._selected_index >= 0:
            self._delete_roi_at(self._selected_index)

    def _select_roi(self, index: int):
        self._selected_index = index
        self.update()

    def _image_rect_to_widget(self, rect: QRectF) -> QRectF:
        transform = self._transform()
        x1, y1 = transform.image_to_widget(rect.x(), rect.y())
        x2, y2 = transform.image_to_widget(rect.right(), rect.bottom())
        return QRectF(QPointF(x1, y1), QPointF(x2, y2))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), VIEWER_BG)
        if self._qimage is None:
            painter.setPen(VIEWER_PLACEHOLDER)
            painter.drawText(self.rect(), Qt.AlignCenter, "Load a folder to begin")
            return

        transform = self._transform()
        iw, ih = self._img_size()
        ox, oy = transform.offset
        dw, dh = iw * transform.scale, ih * transform.scale
        painter.drawImage(QRectF(ox, oy, dw, dh), self._qimage)

        for i, roi in enumerate(self._rois):
            img_rect = QRectF(
                roi.x() * iw, roi.y() * ih, roi.width() * iw, roi.height() * ih)
            wr = self._image_rect_to_widget(img_rect)
            selected = i == self._selected_index
            color = VIEWER_ROI_SELECTED if selected else VIEWER_ROI
            width = 3 if selected else 2
            painter.setPen(QPen(color, width))
            painter.drawRect(wr)
            painter.drawText(wr.topLeft() + QPointF(3, 14), str(i + 1))

        if self._drag_img is not None:
            wr = self._image_rect_to_widget(self._drag_img)
            painter.setPen(QPen(VIEWER_DRAG, 1, Qt.DashLine))
            painter.drawRect(wr)

        painter.setPen(VIEWER_ZOOM_TEXT)
        painter.drawText(
            self.rect().adjusted(0, 0, -8, -8),
            Qt.AlignBottom | Qt.AlignRight,
            f"{self._zoom * 100:.0f}%",
        )

    def wheelEvent(self, event):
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

    def _start_pan(self, pos: QPointF):
        self._panning = True
        self._pan_anchor = pos
        self._pan_origin = QPointF(self._pan)

    def _update_pan(self, pos: QPointF):
        if not self._panning:
            return
        delta = pos - self._pan_anchor
        self._pan = self._pan_origin + delta
        self.update()

    def _stop_pan(self):
        self._panning = False

    def _start_roi_drag(self, image_point: QPointF):
        self._dragging = True
        self._drag_start = image_point
        self._drag_img = QRectF(image_point, image_point)

    def mousePressEvent(self, event):
        if self._qimage is None and not self._pick_mode:
            return
        pos = event.position()
        button = event.button()

        if button == Qt.MiddleButton or (button == Qt.LeftButton and self._space_pressed):
            self._start_pan(pos)
            return

        if button == Qt.RightButton and not self._pick_mode:
            hit = hit_test_roi_index(
                pos.x(), pos.y(), self._rois_norm_objects(), self._transform())
            if hit is not None:
                self._select_roi(hit)
                menu = QMenu(self)
                delete_action = menu.addAction("Delete ROI")
                chosen = menu.exec(event.globalPosition().toPoint())
                if chosen == delete_action:
                    self._delete_roi_at(hit)
            return

        if button != Qt.LeftButton:
            return

        if self._pick_mode:
            transform = self._transform()
            ix, iy = transform.widget_to_image(pos.x(), pos.y())
            self._start_roi_drag(QPointF(ix, iy))
            self.setFocus()
            self.update()
            return

        hit = hit_test_roi_index(
            pos.x(), pos.y(), self._rois_norm_objects(), self._transform())
        if hit is not None:
            self._select_roi(hit)
            self.setFocus()
            return

        self._selected_index = -1
        transform = self._transform()
        ix, iy = transform.widget_to_image(pos.x(), pos.y())
        self._start_roi_drag(QPointF(ix, iy))
        self.setFocus()
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._panning:
            self._update_pan(pos)
            return
        if not self._dragging:
            return
        transform = self._transform()
        ix, iy = transform.widget_to_image(pos.x(), pos.y())
        self._drag_img = QRectF(self._drag_start, QPointF(ix, iy)).normalized()
        self.update()

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._stop_pan()
            return
        if not self._dragging:
            return
        self._dragging = False
        if self._drag_img is not None and self._qimage is not None:
            iw, ih = self._img_size()
            r = self._drag_img.normalized()
            min_img = self._MIN_DRAG_PX / max(self._transform().scale, 1e-6)
            if r.width() >= min_img and r.height() >= min_img:
                norm = NormRect(
                    r.x() / iw, r.y() / ih, r.width() / iw, r.height() / ih)
                if self._pick_mode:
                    self._finish_roi_pick(norm)
                else:
                    self._record_undo()
                    self._rois.append(QRectF(norm.x, norm.y, norm.width, norm.height))
        self._drag_img = None
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            event.accept()
            return
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self._delete_selected_roi()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_pressed = False
            event.accept()
            return
        super().keyReleaseEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update()

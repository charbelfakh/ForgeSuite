"""Small themed icons for toolbar and scrollbars."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from ui.theme import ACCENT, ACCENT_BLUE, ERROR, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY


def _draw_play(painter: QPainter, rect: QRectF, color: QColor) -> None:
    cx, cy = rect.center().x(), rect.center().y()
    size = min(rect.width(), rect.height()) * 0.32
    triangle = QPolygonF(
        [
            QPointF(cx - size * 0.45, cy - size),
            QPointF(cx - size * 0.45, cy + size),
            QPointF(cx + size * 0.75, cy),
        ]
    )
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(triangle)


def _draw_stop(painter: QPainter, rect: QRectF, color: QColor) -> None:
    inset = min(rect.width(), rect.height()) * 0.28
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 2, 2)


def _draw_repeat(painter: QPainter, rect: QRectF, color: QColor) -> None:
    pen = QPen(color, 1.8)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    cx, cy = rect.center().x(), rect.center().y()
    radius = min(rect.width(), rect.height()) * 0.28
    painter.drawArc(
        int(cx - radius),
        int(cy - radius),
        int(radius * 2),
        int(radius * 2),
        45 * 16,
        270 * 16,
    )
    arrow = QPolygonF(
        [
            QPointF(cx + radius * 0.55, cy - radius * 0.95),
            QPointF(cx + radius * 1.05, cy - radius * 0.55),
            QPointF(cx + radius * 0.45, cy - radius * 0.35),
        ]
    )
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(arrow)


def _themed_icon(draw_fn, color: QColor, size: int = 24) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw_fn(painter, QRectF(0, 0, size, size), color)
    painter.end()
    return QIcon(pixmap)


def _draw_roi_section(painter: QPainter, rect: QRectF, color: QColor) -> None:
    inset = min(rect.width(), rect.height()) * 0.18
    frame = rect.adjusted(inset, inset, -inset, -inset)
    pen = QPen(color, 1.8)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(frame, 2, 2)
    handle = min(frame.width(), frame.height()) * 0.16
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    for corner in (
        frame.topLeft(),
        frame.topRight(),
        frame.bottomRight(),
        frame.bottomLeft(),
    ):
        painter.drawEllipse(corner, handle * 0.45, handle * 0.45)
    cx, cy = frame.center().x(), frame.center().y()
    painter.drawEllipse(QPointF(cx, cy), handle * 0.35, handle * 0.35)



# ── Palette section icons ────────────────────────────────────────────────────
# A cohesive line-art set (one neutral tone) so the module palette reads as a
# unified, professional toolbox rather than mismatched OS stock icons. Each glyph
# is chosen to map intuitively to what the section does.

def _palette_pen(color: QColor, width: float = 1.8) -> QPen:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _draw_general(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # 2×2 grid of rounded tiles → generic building blocks / modules.
    s = rect.width()
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    cell, gap, x0, y0 = s * 0.30, s * 0.10, s * 0.16, s * 0.16
    for ix in (0, 1):
        for iy in (0, 1):
            painter.drawRoundedRect(
                QRectF(x0 + ix * (cell + gap), y0 + iy * (cell + gap), cell, cell),
                1.6, 1.6,
            )


def _draw_anomaly(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Magnifier over a flaw → inspecting for anomalies.
    s = rect.width()
    cx, cy, r = s * 0.42, s * 0.42, s * 0.24
    painter.setPen(_palette_pen(color, 1.9))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), r, r)
    painter.drawLine(
        QPointF(cx + r * 0.72, cy + r * 0.72), QPointF(s * 0.82, s * 0.82)
    )
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), s * 0.05, s * 0.05)


def _draw_verdict(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Checkmark → pass/fail decision.
    s = rect.width()
    painter.setPen(_palette_pen(color, 2.3))
    painter.setBrush(Qt.NoBrush)
    painter.drawPolyline(
        QPolygonF([
            QPointF(s * 0.22, s * 0.52),
            QPointF(s * 0.42, s * 0.72),
            QPointF(s * 0.78, s * 0.30),
        ])
    )


def _draw_outputs(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Display/monitor → result panel output nodes.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(s * 0.16, s * 0.20, s * 0.68, s * 0.44), 2, 2)
    painter.drawLine(QPointF(s * 0.50, s * 0.64), QPointF(s * 0.50, s * 0.78))
    painter.drawLine(QPointF(s * 0.36, s * 0.80), QPointF(s * 0.64, s * 0.80))


def _draw_measurement(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Dimension line with end ticks + arrowheads → caliper measurement.
    s = rect.width()
    y = s * 0.5
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawLine(QPointF(s * 0.20, s * 0.30), QPointF(s * 0.20, s * 0.70))
    painter.drawLine(QPointF(s * 0.80, s * 0.30), QPointF(s * 0.80, s * 0.70))
    painter.drawLine(QPointF(s * 0.20, y), QPointF(s * 0.80, y))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    a = s * 0.07
    painter.drawPolygon(QPolygonF([
        QPointF(s * 0.20, y), QPointF(s * 0.20 + a, y - a * 0.8),
        QPointF(s * 0.20 + a, y + a * 0.8),
    ]))
    painter.drawPolygon(QPolygonF([
        QPointF(s * 0.80, y), QPointF(s * 0.80 - a, y - a * 0.8),
        QPointF(s * 0.80 - a, y + a * 0.8),
    ]))


def _draw_blob(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Scattered circles of varying size → connected-component blobs.
    s = rect.width()
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.34, s * 0.36), s * 0.13, s * 0.13)
    painter.drawEllipse(QPointF(s * 0.66, s * 0.30), s * 0.08, s * 0.08)
    painter.drawEllipse(QPointF(s * 0.60, s * 0.64), s * 0.15, s * 0.15)
    painter.drawEllipse(QPointF(s * 0.28, s * 0.66), s * 0.06, s * 0.06)


def _draw_template(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Crosshair reticle → locate a known template/pattern.
    s = rect.width()
    cx, cy, r = s * 0.5, s * 0.5, s * 0.24
    painter.setPen(_palette_pen(color, 1.8))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), r, r)
    tick = s * 0.10
    painter.drawLine(QPointF(cx, cy - r - tick), QPointF(cx, cy - r + tick * 0.4))
    painter.drawLine(QPointF(cx, cy + r - tick * 0.4), QPointF(cx, cy + r + tick))
    painter.drawLine(QPointF(cx - r - tick, cy), QPointF(cx - r + tick * 0.4, cy))
    painter.drawLine(QPointF(cx + r - tick * 0.4, cy), QPointF(cx + r + tick, cy))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), s * 0.04, s * 0.04)


def _draw_detection(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Bounding box with corner brackets → object detection.
    s = rect.width()
    painter.setPen(_palette_pen(color, 2.0))
    painter.setBrush(Qt.NoBrush)
    x0, y0, x1, y1 = s * 0.20, s * 0.24, s * 0.80, s * 0.76
    arm = s * 0.16
    # Each corner = two short strokes (an L bracket).
    painter.drawLine(QPointF(x0, y0), QPointF(x0 + arm, y0))
    painter.drawLine(QPointF(x0, y0), QPointF(x0, y0 + arm))
    painter.drawLine(QPointF(x1, y0), QPointF(x1 - arm, y0))
    painter.drawLine(QPointF(x1, y0), QPointF(x1, y0 + arm))
    painter.drawLine(QPointF(x0, y1), QPointF(x0 + arm, y1))
    painter.drawLine(QPointF(x0, y1), QPointF(x0, y1 - arm))
    painter.drawLine(QPointF(x1, y1), QPointF(x1 - arm, y1))
    painter.drawLine(QPointF(x1, y1), QPointF(x1, y1 - arm))


def _draw_text(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Lines of text (decreasing width) → text / OCR reading.
    s = rect.width()
    painter.setPen(_palette_pen(color, 2.0))
    for y, right in ((0.32, 0.78), (0.50, 0.70), (0.68, 0.58)):
        painter.drawLine(QPointF(s * 0.22, s * y), QPointF(s * right, s * y))


def _draw_preprocess(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Sliders → image adjustment / filtering.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    for y, knob in ((0.34, 0.36), (0.52, 0.64), (0.70, 0.48)):
        painter.setPen(_palette_pen(color, 1.8))
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(QPointF(s * 0.18, s * y), QPointF(s * 0.82, s * y))
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(QPointF(s * knob, s * y), s * 0.07, s * 0.07)


def _draw_color(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Three overlapping circles → color channels / segmentation.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    r = s * 0.18
    for cx, cy in ((0.50, 0.38), (0.38, 0.60), (0.62, 0.60)):
        painter.drawEllipse(QPointF(s * cx, s * cy), r, r)


def _draw_fixture(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Corner registration ticks + center crosshair → part alignment / fixturing.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    x0, y0, x1, y1, arm = s * 0.18, s * 0.18, s * 0.82, s * 0.82, s * 0.12
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        painter.drawLine(QPointF(cx, cy), QPointF(cx + sx * arm, cy))
        painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * arm))
    cx, cy, ch = s * 0.5, s * 0.5, s * 0.12
    painter.drawLine(QPointF(cx - ch, cy), QPointF(cx + ch, cy))
    painter.drawLine(QPointF(cx, cy - ch), QPointF(cx, cy + ch))


def _draw_geometry(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Circle with a radius → geometric fitting (circle/diameter).
    s = rect.width()
    cx, cy, r = s * 0.5, s * 0.5, s * 0.28
    painter.setPen(_palette_pen(color, 1.8))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(cx, cy), r, r)
    painter.drawLine(QPointF(cx, cy), QPointF(cx + r, cy))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), s * 0.04, s * 0.04)


# ── Per-module icons ─────────────────────────────────────────────────────────

def _draw_source_image(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Photo frame with a mountain/sun → source image loader.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(rect.adjusted(s * 0.14, s * 0.18, -s * 0.14, -s * 0.18), 2, 2)
    # Sun
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.36, s * 0.36), s * 0.07, s * 0.07)
    # Mountain
    painter.drawPolygon(QPolygonF([
        QPointF(s * 0.22, s * 0.72),
        QPointF(s * 0.50, s * 0.46),
        QPointF(s * 0.78, s * 0.72),
    ]))


def _draw_crop(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Two crop-tool L-brackets with an arrow suggesting trim.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    arm = s * 0.20
    for (cx, cy, sx, sy) in (
        (s * 0.22, s * 0.22, 1, 1), (s * 0.78, s * 0.78, -1, -1)
    ):
        painter.drawLine(QPointF(cx, cy), QPointF(cx + sx * arm, cy))
        painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * arm))
    pen = QPen(color, 1.4)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.drawRect(QRectF(s * 0.30, s * 0.30, s * 0.40, s * 0.40))


def _draw_constant_threshold(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # A flat horizontal line (constant) with a tick → fixed threshold value.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawLine(QPointF(s * 0.20, s * 0.50), QPointF(s * 0.80, s * 0.50))
    painter.setPen(_palette_pen(color, 2.2))
    painter.drawLine(QPointF(s * 0.50, s * 0.38), QPointF(s * 0.50, s * 0.62))


def _draw_blur(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Circle with concentric fading rings → gaussian/median blur.
    s = rect.width()
    cx, cy = s * 0.5, s * 0.5
    painter.setBrush(Qt.NoBrush)
    for i, (r, w) in enumerate(((0.28, 1.8), (0.20, 1.4), (0.11, 1.0))):
        alpha = 255 - i * 60
        c = QColor(color)
        c.setAlpha(alpha)
        painter.setPen(_palette_pen(c, w))
        painter.drawEllipse(QPointF(cx, cy), s * r, s * r)


def _draw_morphology(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Small dots before → larger merged dot after → dilate/erode.
    s = rect.width()
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    for x, y, r in ((0.28, 0.38, 0.07), (0.44, 0.38, 0.07), (0.28, 0.54, 0.07)):
        painter.drawEllipse(QPointF(s * x, s * y), s * r, s * r)
    painter.drawEllipse(QPointF(s * 0.67, s * 0.50), s * 0.16, s * 0.16)
    painter.setPen(_palette_pen(color, 1.4))
    painter.setBrush(Qt.NoBrush)
    painter.drawLine(QPointF(s * 0.50, s * 0.46), QPointF(s * 0.56, s * 0.46))


def _draw_threshold_image(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Half dark / half white split with a vertical threshold line.
    s = rect.width()
    inset = s * 0.16
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 2, 2)
    painter.setPen(_palette_pen(color, 2.0))
    painter.drawLine(QPointF(s * 0.50, s * 0.20), QPointF(s * 0.50, s * 0.80))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.setOpacity(0.35)
    painter.drawRect(QRectF(inset, inset, s * 0.34, s - 2 * inset))
    painter.setOpacity(1.0)


def _draw_contrast(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Sun/brightness icon — rays around a filled circle → contrast/brightness.
    s = rect.width()
    cx, cy, r = s * 0.5, s * 0.5, s * 0.16
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), r, r)
    painter.setPen(_palette_pen(color, 1.6))
    ray = s * 0.10
    gap = s * 0.07
    for angle_frac in range(8):
        import math
        a = math.radians(angle_frac * 45)
        x0 = cx + (r + gap) * math.cos(a)
        y0 = cy + (r + gap) * math.sin(a)
        x1 = cx + (r + gap + ray) * math.cos(a)
        y1 = cy + (r + gap + ray) * math.sin(a)
        painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))


def _draw_color_threshold(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Filled color circle with a cutout/mask silhouette → color segmentation mask.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(s * 0.42, s * 0.46), s * 0.26, s * 0.26)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.42, s * 0.46), s * 0.14, s * 0.14)
    # small mask rectangle to the right
    painter.setOpacity(0.5)
    painter.drawRect(QRectF(s * 0.62, s * 0.30, s * 0.22, s * 0.36))
    painter.setOpacity(1.0)


def _draw_color_presence(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Fill bar with percentage marker → fraction of colour present.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(s * 0.18, s * 0.38, s * 0.64, s * 0.24), 2, 2)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(QRectF(s * 0.18, s * 0.38, s * 0.42, s * 0.24), 2, 2)
    painter.setPen(_palette_pen(color, 1.6))
    painter.drawLine(QPointF(s * 0.50, s * 0.28), QPointF(s * 0.50, s * 0.34))


def _draw_roi_rectangle(painter: QPainter, rect: QRectF, color: QColor) -> None:
    s = rect.width()
    pen = QPen(color, 1.6)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawRect(QRectF(s * 0.20, s * 0.28, s * 0.60, s * 0.44))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    for cx, cy in ((0.20, 0.28), (0.80, 0.28), (0.20, 0.72), (0.80, 0.72)):
        painter.drawEllipse(QPointF(s * cx, s * cy), s * 0.05, s * 0.05)


def _draw_roi_circle(painter: QPainter, rect: QRectF, color: QColor) -> None:
    s = rect.width()
    pen = QPen(color, 1.6)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.28, s * 0.28)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    for cx, cy in ((0.50, 0.22), (0.78, 0.50), (0.50, 0.78), (0.22, 0.50)):
        painter.drawEllipse(QPointF(s * cx, s * cy), s * 0.05, s * 0.05)


def _draw_roi_freehand(painter: QPainter, rect: QRectF, color: QColor) -> None:
    s = rect.width()
    pen = QPen(color, 1.6)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.26, s * 0.60),
        QPointF(s * 0.32, s * 0.30),
        QPointF(s * 0.55, s * 0.22),
        QPointF(s * 0.74, s * 0.40),
        QPointF(s * 0.68, s * 0.72),
        QPointF(s * 0.40, s * 0.78),
        QPointF(s * 0.26, s * 0.60),
    ]))


def _draw_roi_combine(painter: QPainter, rect: QRectF, color: QColor) -> None:
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawEllipse(QPointF(s * 0.40, s * 0.50), s * 0.22, s * 0.22)
    painter.drawEllipse(QPointF(s * 0.60, s * 0.50), s * 0.22, s * 0.22)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.setOpacity(0.5)
    painter.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.12, s * 0.18)
    painter.setOpacity(1.0)


def _draw_fixture_node(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Reuse section icon.
    _draw_fixture(painter, rect, color)


def _draw_tool_inference(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_anomaly(painter, rect, color)


def _draw_threshold_verdict(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Checkmark + a bar showing threshold level.
    s = rect.width()
    painter.setPen(_palette_pen(color, 2.0))
    painter.setBrush(Qt.NoBrush)
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.22, s * 0.54),
        QPointF(s * 0.40, s * 0.70),
        QPointF(s * 0.72, s * 0.30),
    ]))
    painter.setPen(_palette_pen(color, 1.4))
    painter.drawLine(QPointF(s * 0.56, s * 0.22), QPointF(s * 0.56, s * 0.80))


def _draw_count_verdict(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Hash / count symbol (#) → count-based verdict.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawLine(QPointF(s * 0.34, s * 0.24), QPointF(s * 0.28, s * 0.76))
    painter.drawLine(QPointF(s * 0.54, s * 0.24), QPointF(s * 0.48, s * 0.76))
    painter.drawLine(QPointF(s * 0.22, s * 0.42), QPointF(s * 0.64, s * 0.42))
    painter.drawLine(QPointF(s * 0.18, s * 0.58), QPointF(s * 0.60, s * 0.58))


def _draw_math(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # ± symbol → math/arithmetic operation.
    s = rect.width()
    painter.setPen(_palette_pen(color, 2.0))
    painter.drawLine(QPointF(s * 0.30, s * 0.40), QPointF(s * 0.58, s * 0.40))
    painter.drawLine(QPointF(s * 0.44, s * 0.26), QPointF(s * 0.44, s * 0.54))
    painter.drawLine(QPointF(s * 0.30, s * 0.64), QPointF(s * 0.58, s * 0.64))
    painter.setPen(_palette_pen(color, 1.4))
    painter.drawLine(QPointF(s * 0.30, s * 0.70), QPointF(s * 0.58, s * 0.70))


def _draw_combine(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Two verdict check arrows merging → combine verdicts.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.20, s * 0.36), QPointF(s * 0.34, s * 0.52), QPointF(s * 0.50, s * 0.38),
    ]))
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.36, s * 0.56), QPointF(s * 0.50, s * 0.72), QPointF(s * 0.78, s * 0.36),
    ]))


def _draw_score_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Gauge needle → score value.
    s = rect.width()
    import math
    cx, cy, r = s * 0.5, s * 0.62, s * 0.26
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawArc(int(cx - r), int(cy - r), int(r * 2), int(r * 2), 0, 180 * 16)
    painter.setPen(_palette_pen(color, 2.0))
    a = math.radians(130)
    painter.drawLine(QPointF(cx, cy), QPointF(cx + r * 0.8 * math.cos(a), cy - r * 0.8 * math.sin(a)))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), s * 0.04, s * 0.04)


def _draw_heatmap_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Gradient-filled rect → heatmap overlay.
    s = rect.width()
    inset = s * 0.16
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 2, 2)
    painter.setPen(Qt.NoPen)
    for i, alpha in enumerate((0.15, 0.30, 0.50, 0.70, 0.90)):
        c = QColor(color)
        c.setAlphaF(alpha)
        painter.setBrush(c)
        step = (s - 2 * inset) / 5
        painter.drawRect(QRectF(inset + i * step, inset, step, s - 2 * inset))


def _draw_blob_overlay_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Blobs with circles drawn around them → blob overlay output.
    s = rect.width()
    for cx, cy, r in ((0.34, 0.36, 0.12), (0.66, 0.30, 0.08), (0.60, 0.66, 0.14)):
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.setOpacity(0.4)
        painter.drawEllipse(QPointF(s * cx, s * cy), s * r * 0.6, s * r * 0.6)
        painter.setOpacity(1.0)
        painter.setPen(_palette_pen(color, 1.4))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(s * cx, s * cy), s * r, s * r)


def _draw_caliper_measurement_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_measurement(painter, rect, color)


def _draw_display_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # A monitor/screen with a star inside → generic "display anything" output.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    screen = QRectF(s * 0.20, s * 0.24, s * 0.60, s * 0.40)
    painter.drawRoundedRect(screen, s * 0.05, s * 0.05)
    # Stand.
    painter.drawLine(QPointF(s * 0.50, s * 0.64), QPointF(s * 0.50, s * 0.74))
    painter.drawLine(QPointF(s * 0.38, s * 0.76), QPointF(s * 0.62, s * 0.76))
    # Four-point sparkle inside the screen → "any content".
    cx, cy, r = s * 0.50, s * 0.44, s * 0.11
    painter.setPen(_palette_pen(color, 1.4))
    painter.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
    painter.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
    painter.drawLine(QPointF(cx - r * 0.6, cy - r * 0.6), QPointF(cx + r * 0.6, cy + r * 0.6))
    painter.drawLine(QPointF(cx - r * 0.6, cy + r * 0.6), QPointF(cx + r * 0.6, cy - r * 0.6))


def _draw_pose_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Coordinate axes with a dot → pose/position output.
    s = rect.width()
    cx, cy = s * 0.42, s * 0.58
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawLine(QPointF(cx, cy), QPointF(cx + s * 0.30, cy))
    painter.drawLine(QPointF(cx, cy), QPointF(cx, cy - s * 0.30))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(cx, cy), s * 0.04, s * 0.04)
    # arrowheads
    a = s * 0.06
    painter.drawPolygon(QPolygonF([
        QPointF(cx + s * 0.30, cy), QPointF(cx + s * 0.22, cy - a * 0.7),
        QPointF(cx + s * 0.22, cy + a * 0.7),
    ]))
    painter.drawPolygon(QPolygonF([
        QPointF(cx, cy - s * 0.30), QPointF(cx - a * 0.7, cy - s * 0.22),
        QPointF(cx + a * 0.7, cy - s * 0.22),
    ]))


def _draw_caliper_distance(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_measurement(painter, rect, color)


def _draw_caliper_angle(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Two lines meeting at a vertex with an arc → angle measurement.
    s = rect.width()
    import math
    cx, cy = s * 0.38, s * 0.68
    painter.setPen(_palette_pen(color, 1.8))
    painter.drawLine(QPointF(cx, cy), QPointF(cx + s * 0.44, cy))
    painter.drawLine(QPointF(cx, cy), QPointF(cx + s * 0.36, cy - s * 0.40))
    r = s * 0.18
    painter.drawArc(int(cx - r), int(cy - r), int(r * 2), int(r * 2), 0, 42 * 16)


def _draw_caliper_position(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Scan line with single edge marker → position of one edge.
    s = rect.width()
    pen = QPen(color, 1.4)
    pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.drawLine(QPointF(s * 0.20, s * 0.50), QPointF(s * 0.80, s * 0.50))
    painter.setPen(_palette_pen(color, 2.2))
    painter.drawLine(QPointF(s * 0.50, s * 0.30), QPointF(s * 0.50, s * 0.70))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.05, s * 0.05)


def _draw_calibration_constant(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Ruler tick marks → mm/px calibration constant.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.drawLine(QPointF(s * 0.18, s * 0.56), QPointF(s * 0.82, s * 0.56))
    tick_heights = [0.18, 0.10, 0.10, 0.14, 0.10, 0.10, 0.18]
    for i, h in enumerate(tick_heights):
        x = s * 0.18 + i * (s * 0.64 / 6)
        painter.drawLine(QPointF(x, s * 0.56), QPointF(x, s * 0.56 - s * h))


def _draw_calibrate_measurement(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Measurement arrow + "mm" text lines → convert px→mm.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    y = s * 0.50
    painter.drawLine(QPointF(s * 0.18, y), QPointF(s * 0.60, y))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    a = s * 0.07
    painter.drawPolygon(QPolygonF([
        QPointF(s * 0.18, y), QPointF(s * 0.18 + a, y - a * 0.8), QPointF(s * 0.18 + a, y + a * 0.8),
    ]))
    painter.drawPolygon(QPolygonF([
        QPointF(s * 0.60, y), QPointF(s * 0.60 - a, y - a * 0.8), QPointF(s * 0.60 - a, y + a * 0.8),
    ]))
    painter.setPen(_palette_pen(color, 1.4))
    painter.setBrush(Qt.NoBrush)
    painter.drawLine(QPointF(s * 0.68, s * 0.36), QPointF(s * 0.78, s * 0.36))
    painter.drawLine(QPointF(s * 0.68, s * 0.36), QPointF(s * 0.68, s * 0.64))
    painter.drawLine(QPointF(s * 0.68, s * 0.64), QPointF(s * 0.78, s * 0.64))


def _draw_tolerance_verdict(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Value bar inside a tolerance band → pass/fail range check.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.4))
    painter.setBrush(Qt.NoBrush)
    painter.drawRect(QRectF(s * 0.20, s * 0.38, s * 0.60, s * 0.24))
    painter.setPen(_palette_pen(color, 2.2))
    painter.drawLine(QPointF(s * 0.50, s * 0.34), QPointF(s * 0.50, s * 0.66))
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.04, s * 0.04)


def _draw_circle_fit(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_geometry(painter, rect, color)


def _draw_blob_detect(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_blob(painter, rect, color)


def _draw_blob_filter(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Blobs with a funnel → filtering step.
    s = rect.width()
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.34, s * 0.34), s * 0.10, s * 0.10)
    painter.drawEllipse(QPointF(s * 0.62, s * 0.30), s * 0.07, s * 0.07)
    painter.drawEllipse(QPointF(s * 0.58, s * 0.60), s * 0.12, s * 0.12)
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.68, s * 0.30), QPointF(s * 0.80, s * 0.30),
        QPointF(s * 0.72, s * 0.50), QPointF(s * 0.72, s * 0.72),
        QPointF(s * 0.76, s * 0.76),
    ]))


def _draw_template_match(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_template(painter, rect, color)


def _draw_object_detect(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_detection(painter, rect, color)


def _draw_image_classify(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # A tag/label with a checkmark → whole-image classification.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.7))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(s * 0.22, s * 0.30, s * 0.46, s * 0.40), s * 0.05, s * 0.05)
    # Checkmark inside.
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.32, s * 0.50),
        QPointF(s * 0.40, s * 0.60),
        QPointF(s * 0.58, s * 0.38),
    ]))
    # Tag hole + string corner.
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(QPointF(s * 0.70, s * 0.34), s * 0.03, s * 0.03)


def _draw_text_read(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Barcode stripes + magnifier → reading text/barcodes.
    s = rect.width()
    for x, w in ((0.20, 0.04), (0.26, 0.02), (0.30, 0.05), (0.37, 0.02), (0.41, 0.04)):
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(QRectF(s * x, s * 0.28, s * w, s * 0.44))
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    r = s * 0.16
    painter.drawEllipse(QPointF(s * 0.68, s * 0.44), r, r)
    painter.drawLine(QPointF(s * 0.68 + r * 0.72, s * 0.44 + r * 0.72),
                     QPointF(s * 0.82, s * 0.78))


def _draw_barcode(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Vertical stripes of varying width → 1D barcode.
    s = rect.width()
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    for x, w in ((0.18, 0.05), (0.26, 0.03), (0.32, 0.06), (0.41, 0.03),
                 (0.47, 0.05), (0.55, 0.03), (0.60, 0.07), (0.70, 0.03), (0.76, 0.05)):
        painter.drawRect(QRectF(s * x, s * 0.24, s * w, s * 0.52))


def _draw_qrcode(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Three finder squares + scattered modules → QR code.
    s = rect.width()
    pen = _palette_pen(color, 1.4)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)
    f = s * 0.22  # finder size
    for fx, fy in ((0.18, 0.18), (0.60, 0.18), (0.18, 0.60)):
        painter.drawRect(QRectF(s * fx, s * fy, f, f))
        painter.setBrush(color)
        painter.drawRect(QRectF(s * fx + f * 0.3, s * fy + f * 0.3, f * 0.4, f * 0.4))
        painter.setBrush(Qt.NoBrush)
    # A few data modules in the open lower-right quadrant.
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    m = s * 0.09
    for mx, my in ((0.60, 0.60), (0.74, 0.60), (0.60, 0.74), (0.74, 0.74), (0.67, 0.67)):
        painter.drawRect(QRectF(s * mx, s * my, m, m))


def _draw_ocr(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Capital 'A' over a baseline → printed-text OCR.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.8))
    painter.setBrush(Qt.NoBrush)
    apex = QPointF(s * 0.50, s * 0.24)
    painter.drawLine(apex, QPointF(s * 0.30, s * 0.66))
    painter.drawLine(apex, QPointF(s * 0.70, s * 0.66))
    painter.drawLine(QPointF(s * 0.38, s * 0.50), QPointF(s * 0.62, s * 0.50))
    painter.drawLine(QPointF(s * 0.24, s * 0.78), QPointF(s * 0.76, s * 0.78))


def _draw_text_match_verdict(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Text lines + checkmark → pattern match verdict.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    for y in (0.36, 0.50):
        painter.drawLine(QPointF(s * 0.20, s * y), QPointF(s * 0.58, s * y))
    painter.setPen(_palette_pen(color, 2.0))
    painter.drawPolyline(QPolygonF([
        QPointF(s * 0.60, s * 0.60), QPointF(s * 0.68, s * 0.70), QPointF(s * 0.80, s * 0.52),
    ]))


def _draw_text_output(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Monitor with text lines → text output display.
    s = rect.width()
    painter.setPen(_palette_pen(color, 1.6))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(s * 0.16, s * 0.20, s * 0.68, s * 0.44), 2, 2)
    for y in (0.34, 0.44, 0.54):
        painter.drawLine(QPointF(s * 0.26, s * y), QPointF(s * 0.72, s * y))
    painter.drawLine(QPointF(s * 0.50, s * 0.64), QPointF(s * 0.50, s * 0.78))
    painter.drawLine(QPointF(s * 0.36, s * 0.80), QPointF(s * 0.64, s * 0.80))


_NODE_ICON_DRAW: dict[str, object] = {
    "SourceImageNode": _draw_source_image,
    "CropNode": _draw_crop,
    "ConstantThresholdNode": _draw_constant_threshold,
    "BlurNode": _draw_blur,
    "MorphologyNode": _draw_morphology,
    "ThresholdImageNode": _draw_threshold_image,
    "ContrastNode": _draw_contrast,
    "ColorThresholdNode": _draw_color_threshold,
    "ColorPresenceNode": _draw_color_presence,
    "RoiRectangleNode": _draw_roi_rectangle,
    "RoiCircleNode": _draw_roi_circle,
    "RoiFreehandNode": _draw_roi_freehand,
    "RoiCombineNode": _draw_roi_combine,
    "FixtureNode": _draw_fixture_node,
    "ToolInferenceNode": _draw_tool_inference,
    "ThresholdVerdictNode": _draw_threshold_verdict,
    "CountVerdictNode": _draw_count_verdict,
    "MathNode": _draw_math,
    "CombineNode": _draw_combine,
    "ScoreOutputNode": _draw_score_output,
    "HeatmapOutputNode": _draw_heatmap_output,
    "BlobOverlayOutputNode": _draw_blob_overlay_output,
    "CaliperMeasurementOutputNode": _draw_caliper_measurement_output,
    "PoseOutputNode": _draw_pose_output,
    "DisplayOutputNode": _draw_display_output,
    "CaliperDistanceNode": _draw_caliper_distance,
    "CaliperAngleNode": _draw_caliper_angle,
    "CaliperPositionNode": _draw_caliper_position,
    "CalibrationConstantNode": _draw_calibration_constant,
    "CalibrateMeasurementNode": _draw_calibrate_measurement,
    "ToleranceVerdictNode": _draw_tolerance_verdict,
    "CircleFitNode": _draw_circle_fit,
    "BlobDetectNode": _draw_blob_detect,
    "BlobFilterNode": _draw_blob_filter,
    "TemplateMatchNode": _draw_template_match,
    "ObjectDetectNode": _draw_object_detect,
    "ImageClassifyNode": _draw_image_classify,
    "TextReadNode": _draw_text_read,
    "BarcodeReadNode": _draw_barcode,
    "QrCodeReadNode": _draw_qrcode,
    "OcrReadNode": _draw_ocr,
    "TextMatchVerdictNode": _draw_text_match_verdict,
    "TextOutputNode": _draw_text_output,
}

_node_icon_cache: dict[str, QIcon] = {}


def node_icon(node_type: str) -> QIcon | None:
    """Return a themed icon for an individual node type, or None if unmapped."""
    draw_fn = _NODE_ICON_DRAW.get(node_type)
    if draw_fn is None:
        return None
    if node_type not in _node_icon_cache:
        _node_icon_cache[node_type] = _themed_icon(draw_fn, QColor(TEXT_SECONDARY))
    return _node_icon_cache[node_type]


_PALETTE_SECTION_DRAW = {
    "General": _draw_general,
    "ROI": _draw_roi_section,
    "Anomaly Detection": _draw_anomaly,
    "Verdicts": _draw_verdict,
    "Outputs": _draw_outputs,
    "Edge Measurement": _draw_measurement,
    "Blob Analysis": _draw_blob,
    "Template Matching": _draw_template,
    "Object Detection": _draw_detection,
    "Text / OCR": _draw_text,
    "Preprocessing": _draw_preprocess,
    "Color": _draw_color,
    "Fixture": _draw_fixture,
    "Geometry": _draw_geometry,
}

_palette_icon_cache: dict[str, QIcon] = {}


def palette_section_icon(section_title: str) -> QIcon | None:
    """Return the themed palette icon for a section, or None if unmapped."""
    draw_fn = _PALETTE_SECTION_DRAW.get(section_title)
    if draw_fn is None:
        return None
    if section_title not in _palette_icon_cache:
        _palette_icon_cache[section_title] = _themed_icon(draw_fn, QColor(TEXT_SECONDARY))
    return _palette_icon_cache[section_title]


def _draw_curved_arrow(painter: QPainter, rect: QRectF, color: QColor) -> None:
    """Draw a clean circular 'undo' arrow (counter-clockwise loop).

    A ~270deg arc with a solid triangular arrowhead tangent to the leading end,
    so it reads as a circular "go back" arrow rather than a spinner hump. The
    redo glyph mirrors this horizontally (see :func:`_draw_redo`).
    """
    import math

    cx, cy = rect.center().x(), rect.center().y()
    r = min(rect.width(), rect.height()) * 0.32
    pen = QPen(color, 1.8)
    pen.setCapStyle(Qt.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    # Arc sweeping from the lower-right, up over the top, down to the left and
    # under — leaving a gap at the bottom. Qt angles: CCW from 3 o'clock.
    start_deg, span_deg = -40.0, 250.0
    painter.drawArc(QRectF(cx - r, cy - r, r * 2, r * 2), int(start_deg * 16), int(span_deg * 16))

    # Leading endpoint (where the arrow points) and the tangent direction there.
    end = math.radians(start_deg + span_deg)
    ex = cx + r * math.cos(end)
    ey = cy - r * math.sin(end)
    # Tangent for a CCW sweep, pointing in the direction of travel.
    tx, ty = -math.sin(end), -math.cos(end)
    # Perpendicular, for the arrowhead's width.
    px, py = -ty, tx

    head = r * 0.95
    half = r * 0.42
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([
        QPointF(ex + tx * head, ey + ty * head),          # tip, ahead along tangent
        QPointF(ex + px * half, ey + py * half),          # one wing
        QPointF(ex - px * half, ey - py * half),          # other wing
    ]))


def _draw_undo(painter: QPainter, rect: QRectF, color: QColor) -> None:
    _draw_curved_arrow(painter, rect, color)


def _draw_redo(painter: QPainter, rect: QRectF, color: QColor) -> None:
    # Mirror horizontally about the icon centre so the loop points the other way.
    painter.save()
    painter.translate(rect.center().x() * 2, 0)
    painter.scale(-1, 1)
    _draw_curved_arrow(painter, rect, color)
    painter.restore()


def undo_icon(*, active: bool = True) -> QIcon:
    color = QColor(TEXT_PRIMARY if active else TEXT_MUTED)
    return _themed_icon(_draw_undo, color)


def redo_icon(*, active: bool = True) -> QIcon:
    color = QColor(TEXT_PRIMARY if active else TEXT_MUTED)
    return _themed_icon(_draw_redo, color)


def play_icon(*, active: bool = True) -> QIcon:
    color = QColor(TEXT_PRIMARY if active else TEXT_MUTED)
    return _themed_icon(_draw_play, color)


def stop_icon() -> QIcon:
    return _themed_icon(_draw_stop, QColor(TEXT_PRIMARY))


def auto_run_icon(*, active: bool = True) -> QIcon:
    color = QColor(TEXT_SECONDARY if active else TEXT_MUTED)
    return _themed_icon(_draw_repeat, color)


def toolbar_icon_size() -> QSize:
    return QSize(20, 20)

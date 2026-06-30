"""Pure coordinate math for the image viewer (no Qt)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class NormRect:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class ViewTransform:
    """Maps between widget, image-pixel, and normalized [0,1] coordinates."""

    image_width: float
    image_height: float
    widget_width: float
    widget_height: float
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    min_zoom: float = 0.2
    max_zoom: float = 8.0

    @property
    def fit_scale(self) -> float:
        if self.image_width <= 0 or self.image_height <= 0:
            return 1.0
        return min(
            self.widget_width / self.image_width,
            self.widget_height / self.image_height,
        )

    @property
    def scale(self) -> float:
        return self.fit_scale * self.zoom

    @property
    def offset(self) -> tuple[float, float]:
        dw = self.image_width * self.scale
        dh = self.image_height * self.scale
        ox = (self.widget_width - dw) / 2.0 + self.pan_x
        oy = (self.widget_height - dh) / 2.0 + self.pan_y
        return ox, oy

    def clamp_zoom(self, zoom: float) -> float:
        return max(self.min_zoom, min(self.max_zoom, zoom))

    def widget_to_image(self, wx: float, wy: float) -> tuple[float, float]:
        ox, oy = self.offset
        scale = self.scale or 1.0
        x = (wx - ox) / scale
        y = (wy - oy) / scale
        x = max(0.0, min(self.image_width, x))
        y = max(0.0, min(self.image_height, y))
        return x, y

    def image_to_widget(self, ix: float, iy: float) -> tuple[float, float]:
        ox, oy = self.offset
        return ix * self.scale + ox, iy * self.scale + oy

    def norm_to_image_rect(self, rect: NormRect) -> tuple[float, float, float, float]:
        return (
            rect.x * self.image_width,
            rect.y * self.image_height,
            rect.width * self.image_width,
            rect.height * self.image_height,
        )

    def image_rect_to_norm(
        self, x: float, y: float, width: float, height: float
    ) -> NormRect:
        iw = self.image_width or 1.0
        ih = self.image_height or 1.0
        return NormRect(x / iw, y / ih, width / iw, height / ih)

    def norm_rect_to_widget_rect(self, rect: NormRect) -> tuple[float, float, float, float]:
        ix, iy, iw, ih = self.norm_to_image_rect(rect)
        x1, y1 = self.image_to_widget(ix, iy)
        x2, y2 = self.image_to_widget(ix + iw, iy + ih)
        return min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)

    def widget_to_norm(self, wx: float, wy: float) -> tuple[float, float]:
        ix, iy = self.widget_to_image(wx, wy)
        iw = self.image_width or 1.0
        ih = self.image_height or 1.0
        return ix / iw, iy / ih

    def zoom_at(self, wx: float, wy: float, new_zoom: float) -> ViewTransform:
        """Return a new transform zoomed around a widget point."""
        zoom = self.clamp_zoom(new_zoom)
        ix, iy = self.widget_to_image(wx, wy)
        new_scale = self.fit_scale * zoom
        dw = self.image_width * new_scale
        dh = self.image_height * new_scale
        base_ox = (self.widget_width - dw) / 2.0
        base_oy = (self.widget_height - dh) / 2.0
        pan_x = wx - ix * new_scale - base_ox
        pan_y = wy - iy * new_scale - base_oy
        return ViewTransform(
            image_width=self.image_width,
            image_height=self.image_height,
            widget_width=self.widget_width,
            widget_height=self.widget_height,
            zoom=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            min_zoom=self.min_zoom,
            max_zoom=self.max_zoom,
        )

    def fit_to_window(self) -> ViewTransform:
        return ViewTransform(
            image_width=self.image_width,
            image_height=self.image_height,
            widget_width=self.widget_width,
            widget_height=self.widget_height,
            zoom=1.0,
            pan_x=0.0,
            pan_y=0.0,
            min_zoom=self.min_zoom,
            max_zoom=self.max_zoom,
        )


def _distance_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0.0 and dy == 0.0:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5


def distance_to_rect_border(wx: float, wy: float, rx: float, ry: float, rw: float, rh: float) -> float:
    """Minimum distance in widget space from a point to a rectangle border."""
    if rw <= 0 or rh <= 0:
        return float("inf")
    x2 = rx + rw
    y2 = ry + rh
    edges = (
        (rx, ry, x2, ry),
        (x2, ry, x2, y2),
        (x2, y2, rx, y2),
        (rx, y2, rx, ry),
    )
    return min(_distance_to_segment(wx, wy, *edge) for edge in edges)


def hit_test_roi_index(
    wx: float,
    wy: float,
    rois: list[NormRect],
    transform: ViewTransform,
    tolerance_px: float = 8.0,
) -> Optional[int]:
    """Return the topmost ROI index whose border/label area is near the point."""
    best_index: Optional[int] = None
    best_distance = float("inf")
    for index in range(len(rois) - 1, -1, -1):
        wx0, wy0, ww, wh = transform.norm_rect_to_widget_rect(rois[index])
        dist = distance_to_rect_border(wx, wy, wx0, wy0, ww, wh)
        label_rect = (wx0, wy0, min(ww, 28.0), min(wh, 20.0))
        lx, ly, lw, lh = label_rect
        if lx <= wx <= lx + lw and ly <= wy <= ly + lh:
            return index
        if dist <= tolerance_px and dist < best_distance:
            best_index = index
            best_distance = dist
    return best_index


def delete_roi_at_index(rois: list[NormRect], index: int) -> list[NormRect]:
    """Remove one ROI; remaining entries keep order and display as 1..N."""
    if index < 0 or index >= len(rois):
        raise IndexError(f"ROI index out of range: {index}")
    return [rect for i, rect in enumerate(rois) if i != index]


def norm_rects_to_tuples(rois: list[NormRect]) -> list[tuple[float, float, float, float]]:
    return [(r.x, r.y, r.width, r.height) for r in rois]


def tuples_to_norm_rects(items: list[tuple[float, float, float, float]]) -> list[NormRect]:
    return [NormRect(x, y, w, h) for x, y, w, h in items]

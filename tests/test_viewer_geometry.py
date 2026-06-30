"""Unit tests for viewer coordinate mapping (no Qt event loop)."""

from __future__ import annotations

import pytest

from core.viewer_geometry import (
    NormRect,
    ViewTransform,
    delete_roi_at_index,
    hit_test_roi_index,
)


def _transform(**kwargs) -> ViewTransform:
    defaults = dict(
        image_width=1000.0,
        image_height=500.0,
        widget_width=800.0,
        widget_height=400.0,
        zoom=1.0,
        pan_x=0.0,
        pan_y=0.0,
    )
    defaults.update(kwargs)
    return ViewTransform(**defaults)


def test_widget_image_widget_round_trip_center():
    t = _transform()
    wx, wy = 400.0, 200.0
    ix, iy = t.widget_to_image(wx, wy)
    back_x, back_y = t.image_to_widget(ix, iy)
    assert back_x == pytest.approx(wx, abs=1e-6)
    assert back_y == pytest.approx(wy, abs=1e-6)


def test_widget_to_norm_and_back():
    t = _transform()
    wx, wy = 500.0, 250.0
    nx, ny = t.widget_to_norm(wx, wy)
    ix, iy = nx * t.image_width, ny * t.image_height
    back_x, back_y = t.image_to_widget(ix, iy)
    assert back_x == pytest.approx(wx, abs=1e-6)
    assert back_y == pytest.approx(wy, abs=1e-6)


def test_norm_rect_widget_round_trip():
    t = _transform(zoom=2.0, pan_x=10.0, pan_y=-5.0)
    rect = NormRect(0.1, 0.2, 0.3, 0.4)
    wx, wy, ww, wh = t.norm_rect_to_widget_rect(rect)
    ix1, iy1 = t.widget_to_image(wx, wy)
    ix2, iy2 = t.widget_to_image(wx + ww, wy + wh)
    norm = t.image_rect_to_norm(ix1, iy1, ix2 - ix1, iy2 - iy1)
    assert norm.x == pytest.approx(rect.x, abs=1e-6)
    assert norm.y == pytest.approx(rect.y, abs=1e-6)
    assert norm.width == pytest.approx(rect.width, abs=1e-6)
    assert norm.height == pytest.approx(rect.height, abs=1e-6)


def test_zoom_at_keeps_cursor_image_point_stable():
    t = _transform()
    wx, wy = 420.0, 210.0
    before_ix, before_iy = t.widget_to_image(wx, wy)
    t2 = t.zoom_at(wx, wy, 2.5)
    after_ix, after_iy = t2.widget_to_image(wx, wy)
    assert after_ix == pytest.approx(before_ix, abs=1e-4)
    assert after_iy == pytest.approx(before_iy, abs=1e-4)


def test_fit_to_window_resets_zoom_and_pan():
    t = _transform(zoom=3.0, pan_x=40.0, pan_y=-20.0).fit_to_window()
    assert t.zoom == 1.0
    assert t.pan_x == 0.0
    assert t.pan_y == 0.0


def test_delete_roi_renumbers_by_list_order():
    rois = [
        NormRect(0.0, 0.0, 0.1, 0.1),
        NormRect(0.2, 0.2, 0.1, 0.1),
        NormRect(0.4, 0.4, 0.1, 0.1),
    ]
    remaining = delete_roi_at_index(rois, 1)
    assert len(remaining) == 2
    assert remaining[0].x == pytest.approx(0.0)
    assert remaining[1].x == pytest.approx(0.4)


def test_hit_test_prefers_border_over_empty_interior():
    t = _transform()
    rois = [NormRect(0.25, 0.25, 0.5, 0.5)]
    wx, wy, ww, wh = t.norm_rect_to_widget_rect(rois[0])
    border_x = wx + 2.0
    border_y = wy + wh / 2
    assert hit_test_roi_index(border_x, border_y, rois, t, tolerance_px=8.0) == 0

    interior_x = wx + ww * 0.5
    interior_y = wy + wh * 0.5
    assert hit_test_roi_index(interior_x, interior_y, rois, t, tolerance_px=8.0) is None


def test_hit_test_label_area():
    t = _transform()
    rois = [NormRect(0.1, 0.1, 0.8, 0.8)]
    wx, wy, _, _ = t.norm_rect_to_widget_rect(rois[0])
    assert hit_test_roi_index(wx + 5.0, wy + 5.0, rois, t) == 0

"""Pure geometry tests for measurement overlay helpers (no pixmap rendering)."""

from __future__ import annotations

import pytest

from ui.widgets import _scan_perpendicular_unit_vector


def test_scan_perpendicular_unit_vector_is_orthogonal_for_diagonal_scan():
    scan_start = (0.0, 0.0)
    scan_end = (10.0, 10.0)
    perp = _scan_perpendicular_unit_vector(scan_start, scan_end)
    assert perp is not None

    scan_dx = scan_end[0] - scan_start[0]
    scan_dy = scan_end[1] - scan_start[1]
    perp_x, perp_y = perp
    dot = perp_x * scan_dx + perp_y * scan_dy
    assert dot == pytest.approx(0.0, abs=1e-9)
    assert perp_x == pytest.approx(-scan_dy / (10.0 * (2**0.5)), abs=1e-9)
    assert perp_y == pytest.approx(scan_dx / (10.0 * (2**0.5)), abs=1e-9)


def test_perpendicular_line_in_image_bounds_when_perp_x_is_zero():
    """Regression: horizontal scan has perp_x≈0; y-edge loop must use y_edge not y."""
    from ui.widgets import _perpendicular_line_in_image_bounds

    line = _perpendicular_line_in_image_bounds(
        scan_start=(10.0, 50.0),
        scan_end=(200.0, 50.0),
        through_point=(100.0, 50.0),
        image_width=220,
        image_height=100,
    )
    assert line is not None
    (x0, y0), (x1, y1) = line
    assert x0 == pytest.approx(x1, abs=1e-6)
    assert abs(y1 - y0) > 1.0

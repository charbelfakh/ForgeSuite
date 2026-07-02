"""Tests for sub-pixel caliper edge refinement (Qt-free, synthetic profiles)."""

from __future__ import annotations

import numpy as np

from core.caliper import (
    ScanLine,
    _parabolic_peak_offset,
    default_edge_finder,
    measure_distance,
    subpixel_edge_finder,
)


def _smooth_step_profile(center: float, length: int = 40, lo: float = 0.0, hi: float = 255.0) -> np.ndarray:
    """A monotone smooth rising edge centred at *center* (sub-pixel true location)."""
    x = np.arange(length, dtype=np.float64)
    # tanh smoothstep — gradient peak sits at `center`.
    values = lo + (hi - lo) * 0.5 * (1.0 + np.tanh((x - center) / 1.5))
    return values.astype(np.float32)


def test_parabolic_offset_symmetric_is_zero():
    assert _parabolic_peak_offset(1.0, 2.0, 1.0) == 0.0


def test_parabolic_offset_skews_toward_taller_neighbour():
    # Right neighbour taller → peak shifts to +offset; left taller → -offset.
    assert _parabolic_peak_offset(1.0, 2.0, 1.5) > 0.0
    assert _parabolic_peak_offset(1.5, 2.0, 1.0) < 0.0


def test_parabolic_offset_clamped():
    assert -0.5 <= _parabolic_peak_offset(0.0, 0.1, 5.0) <= 0.5


def test_subpixel_finder_recovers_fractional_edge():
    true_center = 20.4
    profile = _smooth_step_profile(true_center)

    integer_edges = default_edge_finder(profile)
    subpixel_edges = subpixel_edge_finder(profile)
    assert integer_edges and subpixel_edges

    # Strongest edge in each (the step).
    int_edge = max(integer_edges, key=lambda e: e.strength)
    sub_edge = max(subpixel_edges, key=lambda e: e.strength)

    assert sub_edge.subpixel_position is not None
    int_err = abs(int_edge.position - true_center)
    sub_err = abs(sub_edge.scan_position - true_center)
    # Sub-pixel localization must be at least as good, and strictly better here.
    assert sub_err <= int_err
    assert sub_err < 0.5


def test_subpixel_position_is_fractional_not_snapped():
    profile = _smooth_step_profile(15.35)
    edges = subpixel_edge_finder(profile)
    strong = max(edges, key=lambda e: e.strength)
    # Not snapped to the integer grid.
    assert abs(strong.scan_position - round(strong.scan_position)) > 1e-3


def test_measure_distance_pixel_path_unchanged_by_default():
    """Default (subpixel=False) keeps exact pixel-resolution behavior."""
    img = np.zeros((40, 120, 3), dtype=np.uint8)
    img[:, 40:80] = 255
    scan = ScanLine(start=(0.0, 20.0), end=(119.0, 20.0), band_width=3)

    px = measure_distance(img, scan_line=scan, edge_select="outer")
    assert px is not None
    assert px.unit == "px"
    # Integer-resolution distance between the two strong edges (~40 px wide bar).
    assert abs(px.value - 40.0) <= 1.0


def test_measure_distance_subpixel_close_to_pixel_result():
    img = np.zeros((40, 120, 3), dtype=np.uint8)
    img[:, 40:80] = 255
    scan = ScanLine(start=(0.0, 20.0), end=(119.0, 20.0), band_width=3)

    px = measure_distance(img, scan_line=scan, edge_select="outer")
    sub = measure_distance(img, scan_line=scan, edge_select="outer", subpixel=True)
    assert px is not None and sub is not None
    # Sub-pixel refinement should not move a clean integer edge by more than a pixel.
    assert abs(sub.value - px.value) < 1.0

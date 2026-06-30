"""Tests for core.geometry circle fitting (Qt-free)."""

from __future__ import annotations

import cv2
import numpy as np

from core.caliper import Calibration, CircleMeasurementGeometry, calibrate_measurement
from core.geometry import fit_circle


def _circle_image(radius: int = 30) -> np.ndarray:
    img = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.circle(img, (80, 80), radius, (255, 255, 255), -1)
    return img


def test_fit_circle_finds_diameter():
    m = fit_circle(_circle_image(30))
    assert m is not None
    assert m.measure_type == "diameter"
    assert m.unit == "px"
    assert isinstance(m.geometry, CircleMeasurementGeometry)
    # Diameter ~= 60 px (within Hough tolerance).
    assert abs(m.value - 60.0) < 12.0
    # Center near image middle.
    cx, cy = m.geometry.center
    assert abs(cx - 80) < 10 and abs(cy - 80) < 10


def test_fit_circle_none_on_blank():
    assert fit_circle(np.zeros((100, 100, 3), dtype=np.uint8)) is None


def test_fit_circle_diameter_calibrates_to_mm():
    m = fit_circle(_circle_image(30))
    assert m is not None
    mm = calibrate_measurement(m, Calibration(0.1))
    assert mm.unit == "mm"
    assert mm.value == m.value * 0.1

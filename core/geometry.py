"""Qt-free geometric fitting measurements (OpenCV).

Complements the line-scan caliper with shape fitting. ``fit_circle`` locates the
dominant circle (hole / boss / round part) and returns a ``Measurement`` whose
value is the diameter in pixels — feeding the same Tolerance verdict and px->mm
calibration path as the other measurements.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.caliper import CircleMeasurementGeometry, Measurement


def fit_circle(
    bgr: np.ndarray,
    *,
    dp: float = 1.2,
    min_dist_frac: float = 0.25,
    param1: float = 100.0,
    param2: float = 30.0,
    min_radius_frac: float = 0.05,
    max_radius_frac: float = 0.5,
) -> Measurement | None:
    """Fit the most prominent circle via Hough transform.

    Radius/distance params are expressed as fractions of the smaller image side so
    they are resolution-independent. Returns ``None`` when no circle is found.
    """
    if bgr is None or bgr.size == 0:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else np.asarray(bgr)
    gray = cv2.medianBlur(gray, 5)
    h, w = gray.shape[:2]
    short = float(min(h, w))
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=float(dp),
        minDist=max(1.0, short * float(min_dist_frac)),
        param1=float(param1),
        param2=float(param2),
        minRadius=int(short * float(min_radius_frac)),
        maxRadius=int(short * float(max_radius_frac)),
    )
    if circles is None or len(circles) == 0:
        return None
    # HoughCircles returns strongest first; take it.
    cx, cy, radius = (float(v) for v in np.asarray(circles)[0][0][:3])
    return Measurement(
        measure_type="diameter",
        value=radius * 2.0,
        unit="px",
        geometry=CircleMeasurementGeometry(center=(cx, cy), radius=radius),
    )

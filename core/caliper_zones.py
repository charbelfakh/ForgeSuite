"""Qt-free helpers for caliper inspection zones (rect ↔ scan band)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core import NormRect


@dataclass(frozen=True)
class CaliperScanBand:
    """Normalized scan band stored on caliper node configs."""

    x1: float
    y1: float
    x2: float
    y2: float
    band_width: int


_CALIPER_NODE_TYPES = frozenset(
    {
        "CaliperDistanceNode",
        "CaliperPositionNode",
        "CaliperAngleNode",
    }
)

_BAND_COLORS_BGR = (
    (60, 140, 255),
    (255, 200, 60),
)


def is_caliper_node_type(node_type: str) -> bool:
    return node_type in _CALIPER_NODE_TYPES


def norm_rect_to_scan_band(
    roi: NormRect,
    image_width: int,
    image_height: int,
) -> CaliperScanBand:
    """Convert a picked rectangle into caliper scan-line config (norm endpoints + band width)."""
    width_px = float(roi.width) * float(image_width)
    height_px = float(roi.height) * float(image_height)
    if width_px >= height_px:
        y_norm = float(roi.y) + float(roi.height) * 0.5
        return CaliperScanBand(
            x1=float(roi.x),
            y1=y_norm,
            x2=float(roi.x) + float(roi.width),
            y2=y_norm,
            band_width=max(1, int(round(height_px))),
        )
    x_norm = float(roi.x) + float(roi.width) * 0.5
    return CaliperScanBand(
        x1=x_norm,
        y1=float(roi.y),
        x2=x_norm,
        y2=float(roi.y) + float(roi.height),
        band_width=max(1, int(round(width_px))),
    )


def scan_band_to_norm_rect(
    band: CaliperScanBand,
    image_width: int,
    image_height: int,
) -> NormRect:
    """Approximate inspection rectangle for a stored scan band."""
    iw = max(int(image_width), 1)
    ih = max(int(image_height), 1)
    span_x = abs(float(band.x2) - float(band.x1)) * iw
    span_y = abs(float(band.y2) - float(band.y1)) * ih
    if span_y <= span_x * 0.01:
        y_center = (float(band.y1) + float(band.y2)) * 0.5
        height_norm = float(band.band_width) / ih
        x_lo = min(float(band.x1), float(band.x2))
        x_hi = max(float(band.x1), float(band.x2))
        return NormRect(x_lo, y_center - height_norm * 0.5, x_hi - x_lo, height_norm)
    x_center = (float(band.x1) + float(band.x2)) * 0.5
    width_norm = float(band.band_width) / iw
    y_lo = min(float(band.y1), float(band.y2))
    y_hi = max(float(band.y1), float(band.y2))
    return NormRect(x_center - width_norm * 0.5, y_lo, width_norm, y_hi - y_lo)


def scan_band_from_config(config: dict[str, object], *, prefix: str = "") -> CaliperScanBand:
    """Build a CaliperScanBand from a node config dict.

    *prefix* is ``"r2_"`` for the second scan region of a two-line angle node;
    the second region uses ``r2_x1/y1/x2/y2`` keys and a different default geometry.
    """
    if prefix == "r2_":
        return CaliperScanBand(
            x1=float(config.get("r2_x1", 0.2)),
            y1=float(config.get("r2_y1", 0.8)),
            x2=float(config.get("r2_x2", 0.8)),
            y2=float(config.get("r2_y2", 0.2)),
            band_width=int(config.get("band_width", 7)),
        )
    return CaliperScanBand(
        x1=float(config.get("x1", 0.1)),
        y1=float(config.get("y1", 0.5)),
        x2=float(config.get("x2", 0.9)),
        y2=float(config.get("y2", 0.5)),
        band_width=int(config.get("band_width", 3)),
    )


def caliper_scan_bands_from_config(node_type: str, config: dict[str, object]) -> list[CaliperScanBand]:
    if node_type == "CaliperAngleNode":
        bands = [scan_band_from_config(config)]
        if str(config.get("mode", "two_line")) == "two_line":
            bands.append(scan_band_from_config(config, prefix="r2_"))
        return bands
    return [scan_band_from_config(config)]


def bgr_with_caliper_zones_overlay(
    bgr: np.ndarray,
    bands: list[CaliperScanBand],
    *,
    labels: list[str] | None = None,
) -> np.ndarray:
    """Draw inspection zones as rectangles on a copy of the source image."""
    out = np.array(bgr, copy=True)
    height, width = out.shape[:2]
    thickness = max(2, min(height, width) // 200 or 2)
    label_list = labels or []
    for index, band in enumerate(bands):
        roi = scan_band_to_norm_rect(band, width, height)
        x1 = int(round(roi.x * width))
        y1 = int(round(roi.y * height))
        x2 = int(round((roi.x + roi.width) * width))
        y2 = int(round((roi.y + roi.height) * height))
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        color = _BAND_COLORS_BGR[index % len(_BAND_COLORS_BGR)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if index < len(label_list):
            cv2.putText(
                out,
                label_list[index],
                (x1 + 4, max(y1 + 16, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return out

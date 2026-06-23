"""Pure-OpenCV blob detection and filtering (Qt-free)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BlobInfo:
    """One connected component with geometry normalized to image dimensions."""

    bbox_norm: tuple[float, float, float, float]
    area_px: int
    centroid_norm: tuple[float, float]
    circularity: float


def circularity_from_contour(contour: np.ndarray) -> float:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0.0:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))


def detect_blobs(
    bgr: np.ndarray,
    *,
    threshold_mode: str = "binary",
    threshold_value: float = 127.0,
    connectivity: int = 8,
    min_area: int = 1,
    max_area: int = 10_000_000,
) -> list[BlobInfo]:
    """
    Detect blobs in a BGR (or grayscale) image using connected components.

    *threshold_mode* is ``binary`` (fixed threshold) or ``otsu``.
    Coordinates are normalized to image width/height in [0, 1].
    """
    if threshold_mode not in {"binary", "otsu"}:
        raise ValueError(f"Unsupported threshold_mode: {threshold_mode!r}")
    if connectivity not in {4, 8}:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if threshold_mode == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, float(threshold_value), 255, cv2.THRESH_BINARY)

    conn_flag = 4 if connectivity == 4 else 8
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=conn_flag
    )

    height, width = gray.shape[:2]
    if width <= 0 or height <= 0:
        return []

    blobs: list[BlobInfo] = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label]

        mask = np.where(labels == label, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularity = circularity_from_contour(contours[0]) if contours else 0.0

        blobs.append(
            BlobInfo(
                bbox_norm=(left / width, top / height, bw / width, bh / height),
                area_px=area,
                centroid_norm=(float(cx) / width, float(cy) / height),
                circularity=circularity,
            )
        )
    return blobs


def filter_blobs(
    blobs: list[BlobInfo],
    *,
    min_area: int = 0,
    max_area: int = 10_000_000,
    min_circularity: float = 0.0,
    max_circularity: float = 1.0,
) -> list[BlobInfo]:
    """Return blobs whose area and circularity fall within configured bounds."""
    return [
        blob
        for blob in blobs
        if min_area <= blob.area_px <= max_area
        and min_circularity <= blob.circularity <= max_circularity
    ]

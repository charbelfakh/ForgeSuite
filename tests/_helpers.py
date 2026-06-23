"""Shared helpers for tests (not a test module — safe to import)."""

from __future__ import annotations

import cv2
import numpy as np

from core.template_matching import OrbDetectorParams, prepare_template


def textured_template(size: int = 80) -> np.ndarray:
    """Synthetic template with enough structure for ORB in tests."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(0, size, 6):
        for x in range(0, size, 6):
            if (x // 6 + y // 6) % 2:
                img[y : y + 6, x : x + 6] = (170, 170, 170)
    cv2.rectangle(img, (10, 10), (size - 10, size - 10), (240, 240, 240), -1)
    cv2.circle(img, (size // 2, size // 2), 15, (50, 50, 200), -1)
    cv2.line(img, (12, 12), (size - 12, size - 12), (50, 200, 50), 2)
    for index in range(8):
        cv2.rectangle(img, (10 + index * 7, 15), (14 + index * 7, 24), (200, 150, 50), -1)
    noise = np.random.default_rng(0).integers(0, 40, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def orb_params_for_fixtures() -> OrbDetectorParams:
    """Lower FAST threshold for small synthetic fixtures only (not production)."""
    return OrbDetectorParams(fast_threshold=5, edge_threshold=5)


def prepare_test_artifact(template: np.ndarray):
    return prepare_template(template, detector="orb", orb_params=orb_params_for_fixtures())


def place_template(
    scene: np.ndarray,
    template: np.ndarray,
    x: int,
    y: int,
    *,
    angle_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    output = scene.copy()
    height, width = template.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle_deg, scale)
    rotated = cv2.warpAffine(template, matrix, (width, height))
    rotated_h, rotated_w = rotated.shape[:2]
    y2 = min(output.shape[0], y + rotated_h)
    x2 = min(output.shape[1], x + rotated_w)
    output[y:y2, x:x2] = rotated[: y2 - y, : x2 - x]
    return output

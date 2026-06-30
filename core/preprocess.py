"""Qt-free image preprocessing / conditioning primitives (OpenCV).

Foundational ``image -> image`` operations that run before inspection tools to
make them robust: blur, morphology, thresholding, and contrast normalization.
No ML, no optional dependencies.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

BlurMethod = Literal["gaussian", "median"]
MorphologyOp = Literal["erode", "dilate", "open", "close"]
ThresholdMethod = Literal["binary", "binary_inv", "otsu", "adaptive"]
ContrastMode = Literal["linear", "gamma", "clahe"]

_MORPH_OPS = {
    "erode": cv2.MORPH_ERODE,
    "dilate": cv2.MORPH_DILATE,
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
}


def _odd(value: int, *, minimum: int = 1) -> int:
    """Coerce to an odd integer >= minimum (kernel sizes must be odd)."""
    v = max(int(value), minimum)
    return v if v % 2 == 1 else v + 1


def blur(bgr: np.ndarray, *, method: BlurMethod = "gaussian", ksize: int = 3) -> np.ndarray:
    """Smooth an image with a Gaussian or median kernel."""
    k = _odd(ksize, minimum=1)
    if method == "gaussian":
        return cv2.GaussianBlur(bgr, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(bgr, k)
    raise ValueError(f"Unsupported blur method: {method!r}")


def morphology(
    bgr: np.ndarray,
    *,
    op: MorphologyOp = "open",
    ksize: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Apply a morphological operation with a square structuring element."""
    morph = _MORPH_OPS.get(op)
    if morph is None:
        raise ValueError(f"Unsupported morphology op: {op!r}")
    k = _odd(ksize, minimum=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(bgr, morph, kernel, iterations=max(1, int(iterations)))


def threshold_image(
    bgr: np.ndarray,
    *,
    method: ThresholdMethod = "binary",
    thresh: float = 127.0,
    maxval: float = 255.0,
    block_size: int = 11,
    c: float = 2.0,
) -> np.ndarray:
    """Binarize an image. Returns a 3-channel BGR image so it chains downstream."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if method == "binary":
        _, out = cv2.threshold(gray, float(thresh), float(maxval), cv2.THRESH_BINARY)
    elif method == "binary_inv":
        _, out = cv2.threshold(gray, float(thresh), float(maxval), cv2.THRESH_BINARY_INV)
    elif method == "otsu":
        _, out = cv2.threshold(gray, 0, float(maxval), cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        out = cv2.adaptiveThreshold(
            gray, float(maxval), cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, _odd(block_size, minimum=3), float(c),
        )
    else:
        raise ValueError(f"Unsupported threshold method: {method!r}")
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def adjust_contrast(
    bgr: np.ndarray,
    *,
    mode: ContrastMode = "linear",
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 1.0,
    clip_limit: float = 2.0,
    tile: int = 8,
) -> np.ndarray:
    """Adjust brightness/contrast.

    - ``linear``: ``alpha*pixel + beta`` (contrast gain + brightness offset)
    - ``gamma``: power-law correction ``out = in**(1/gamma)`` (gamma > 1 brightens, < 1 darkens)
    - ``clahe``: contrast-limited adaptive histogram equalization on luminance
    """
    if mode == "linear":
        return cv2.convertScaleAbs(bgr, alpha=float(alpha), beta=float(beta))
    if mode == "gamma":
        g = max(float(gamma), 1e-3)
        lut = np.array([((i / 255.0) ** (1.0 / g)) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(bgr, lut)
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=max(0.1, float(clip_limit)),
                                tileGridSize=(max(1, int(tile)), max(1, int(tile))))
        if bgr.ndim == 2:
            return clahe.apply(bgr)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError(f"Unsupported contrast mode: {mode!r}")

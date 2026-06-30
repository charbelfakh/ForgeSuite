"""Tests for core.preprocess image conditioning (Qt-free)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.preprocess import adjust_contrast, blur, morphology, threshold_image


def _noisy() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)


def test_blur_gaussian_and_median_preserve_shape():
    img = _noisy()
    assert blur(img, method="gaussian", ksize=5).shape == img.shape
    assert blur(img, method="median", ksize=3).shape == img.shape


def test_blur_even_ksize_coerced_odd():
    # ksize 4 → 5 internally; must not raise.
    assert blur(_noisy(), method="gaussian", ksize=4).shape == (40, 40, 3)


def test_blur_rejects_unknown_method():
    with pytest.raises(ValueError):
        blur(_noisy(), method="box")  # type: ignore[arg-type]


def test_morphology_ops():
    img = np.zeros((30, 30, 3), dtype=np.uint8)
    img[10:20, 10:20] = 255
    for op in ("erode", "dilate", "open", "close"):
        out = morphology(img, op=op, ksize=3, iterations=1)
        assert out.shape == img.shape
    with pytest.raises(ValueError):
        morphology(img, op="tophat")  # type: ignore[arg-type]


def test_threshold_methods_return_bgr_binary():
    img = np.zeros((30, 30, 3), dtype=np.uint8)
    img[:, 15:] = 200
    for method in ("binary", "binary_inv", "otsu", "adaptive"):
        out = threshold_image(img, method=method, thresh=100, maxval=255)
        assert out.shape == img.shape
        assert set(np.unique(out)).issubset({0, 255})


def test_contrast_modes():
    img = _noisy()
    assert adjust_contrast(img, mode="linear", alpha=1.5, beta=10).shape == img.shape
    assert adjust_contrast(img, mode="gamma", gamma=0.5).shape == img.shape
    assert adjust_contrast(img, mode="clahe", clip_limit=3.0).shape == img.shape
    with pytest.raises(ValueError):
        adjust_contrast(img, mode="sepia")  # type: ignore[arg-type]


def test_gamma_above_one_brightens():
    # out = in**(1/gamma); gamma>1 → exponent<1 → brightens midtones.
    img = np.full((10, 10, 3), 60, dtype=np.uint8)
    assert adjust_contrast(img, mode="gamma", gamma=2.5).mean() > img.mean()
    assert adjust_contrast(img, mode="gamma", gamma=0.4).mean() < img.mean()

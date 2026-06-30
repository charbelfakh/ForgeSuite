"""Tests for core.color_tools HSV segmentation (Qt-free)."""

from __future__ import annotations

import numpy as np
import pytest

from core.color_tools import color_fraction, color_mask, mask_to_bgr


def _half_red_half_black() -> np.ndarray:
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[:, 10:] = (0, 0, 255)  # BGR red on the right half
    return img


def test_color_mask_selects_red():
    img = _half_red_half_black()
    mask = color_mask(img, h_low=0, s_low=100, v_low=100, h_high=10, s_high=255, v_high=255)
    assert mask.shape == (20, 20)
    # Roughly the right half is selected.
    assert color_fraction(mask) == pytest.approx(0.5, abs=0.1)


def test_color_mask_hue_wraparound():
    # Red wraps 170-179 + 0-10; a wrap range must still catch pure red.
    img = _half_red_half_black()
    mask = color_mask(img, h_low=170, s_low=100, v_low=100, h_high=10, s_high=255, v_high=255)
    assert color_fraction(mask) > 0.3


def test_color_fraction_bounds():
    assert color_fraction(np.zeros((10, 10), np.uint8)) == 0.0
    assert color_fraction(np.full((10, 10), 255, np.uint8)) == pytest.approx(1.0)


def test_mask_to_bgr_shape():
    mask = np.zeros((8, 8), np.uint8)
    out = mask_to_bgr(mask)
    assert out.shape == (8, 8, 3)


def test_hsv_band_from_region_samples_red():
    from core.color_tools import hsv_band_from_region

    img = _half_red_half_black()
    # Sample the right (red) half, then mask with the derived band.
    out = hsv_band_from_region(img, (0.55, 0.1, 0.4, 0.8))
    # A subsequent mask with the derived band should select red strongly.
    mask = color_mask(
        img, h_low=out["h_low"], s_low=out["s_low"], v_low=out["v_low"],
        h_high=out["h_high"], s_high=out["s_high"], v_high=out["v_high"],
    )
    assert color_fraction(mask) > 0.3
    for k in ("h_low", "s_low", "v_low", "h_high", "s_high", "v_high"):
        assert k in out


def test_hsv_band_from_region_clamps_ranges():
    img = _half_red_half_black()
    from core.color_tools import hsv_band_from_region
    out = hsv_band_from_region(img, (0.0, 0.0, 1.0, 1.0))
    assert 0 <= out["h_low"] <= out["h_high"] <= 179
    assert 0 <= out["s_low"] and out["s_high"] <= 255
    assert 0 <= out["v_low"] and out["v_high"] <= 255

"""Tests for core.thresholds helpers (Qt-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.thresholds import (
    load_thresholds,
    parse_threshold,
    set_threshold_value,
    write_active_threshold,
)


def test_set_threshold_value_uses_double_colon_key():
    updated = set_threshold_value({}, "bottle", "patchcore", 0.42)
    assert updated == {"bottle::patchcore": {"threshold": 0.42}}


def test_write_active_threshold_round_trip(tmp_path: Path):
    path = tmp_path / "thresholds.json"
    write_active_threshold(path, "cable", "autoencoder", 0.99)
    data = load_thresholds(path)
    assert parse_threshold(data, "cable", "autoencoder") == pytest.approx(0.99)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "cable::autoencoder" in payload

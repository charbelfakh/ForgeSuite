"""Tests for core.thresholds read helpers (Qt-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.thresholds import load_threshold_from_files, parse_threshold


def test_parse_threshold_double_colon_key():
    data = {"cable::autoencoder": {"threshold": 0.42}}
    assert parse_threshold(data, "cable", "autoencoder") == pytest.approx(0.42)


def test_parse_threshold_missing_returns_none():
    assert parse_threshold({}, "cable", "autoencoder") is None


def test_load_threshold_from_files_reads_first_present(tmp_path: Path):
    missing = tmp_path / "missing.json"
    present = tmp_path / "thresholds.json"
    present.write_text(
        json.dumps({"cable::autoencoder": {"threshold": 0.99}}), encoding="utf-8"
    )
    assert (
        load_threshold_from_files([missing, present], "cable", "autoencoder")
        == pytest.approx(0.99)
    )


def test_load_threshold_from_files_returns_none_when_absent(tmp_path: Path):
    assert load_threshold_from_files([tmp_path / "nope.json"], "cable", "autoencoder") is None

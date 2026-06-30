"""Tests for frozen-build weights path resolution (Phase 9).

Runtime verification of an actual PyInstaller build needs a human (cannot freeze
here); these tests cover the path-resolution logic the frozen exe relies on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import core.models.locations as locations
from core.models.locations import bundled_base_dir, weights_search_base_dirs
from core.models.resolver import _resolve_weights_path


def test_bundled_base_dir_none_when_not_frozen(monkeypatch):
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert bundled_base_dir() is None


def test_bundled_base_dir_uses_meipass_when_frozen(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert bundled_base_dir() == tmp_path


def test_weights_search_includes_bundle_when_frozen(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(locations, "app_base_dir", lambda: tmp_path / "exe")
    bases = weights_search_base_dirs()
    assert tmp_path in bases
    assert (tmp_path / "exe") in bases


def test_resolve_absolute_existing_path(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"W")
    assert _resolve_weights_path(weights, manifest_dir=tmp_path) == weights


def test_resolve_relative_against_manifest_dir(tmp_path: Path):
    (tmp_path / "models" / "abc").mkdir(parents=True)
    weights = tmp_path / "models" / "abc" / "best.pt"
    weights.write_bytes(b"W")
    resolved = _resolve_weights_path(Path("models/abc/best.pt"), manifest_dir=tmp_path)
    assert resolved == weights.resolve()


def test_resolve_relative_against_bundled_base_dir(monkeypatch, tmp_path: Path):
    """When the manifest dir lacks the file, a bundled base dir resolves it."""
    manifest_dir = tmp_path / "manifest_only"
    manifest_dir.mkdir()
    bundle = tmp_path / "bundle"
    (bundle / "models" / "abc").mkdir(parents=True)
    weights = bundle / "models" / "abc" / "best.pt"
    weights.write_bytes(b"W")

    monkeypatch.setattr(
        "core.models.locations.weights_search_base_dirs", lambda: [bundle]
    )
    resolved = _resolve_weights_path(Path("models/abc/best.pt"), manifest_dir=manifest_dir)
    assert resolved == weights.resolve()


def test_resolve_returns_input_when_unresolvable(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("core.models.locations.weights_search_base_dirs", lambda: [])
    missing = Path("models/nope/best.pt")
    assert _resolve_weights_path(missing, manifest_dir=tmp_path) == missing

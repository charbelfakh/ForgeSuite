"""Tests for active-model resolution (Qt-free)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.models.records import ModelRecord
from core.models.resolver import resolve_active_model
from core.models.store import ModelStore
from core.thresholds import write_active_threshold


def _record(
    *,
    record_id: str,
    category: str = "bottle",
    method: str = "patchcore",
    threshold: float = 0.55,
    weights_path: str,
    is_active: bool = False,
) -> ModelRecord:
    return ModelRecord(
        id=record_id,
        name=f"model_{record_id}",
        method=method,
        category=category,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=3,
        threshold=threshold,
        weights_path=weights_path,
        source_data_path=None,
        params={},
        metrics={},
        is_active=is_active,
    )


def test_resolve_active_model_uses_manifest_record(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    manifest = models_dir / "manifest.json"
    thresholds = tmp_path / "thresholds.json"

    weights_a = models_dir / "a" / "bottle_patchcore.pth"
    weights_b = models_dir / "b" / "bottle_patchcore.pth"
    weights_a.parent.mkdir(parents=True)
    weights_b.parent.mkdir(parents=True)
    weights_a.write_bytes(b"weights-a")
    weights_b.write_bytes(b"weights-b")

    store = ModelStore(manifest, thresholds)
    store.add(
        _record(
            record_id="a",
            threshold=0.11,
            weights_path=str(weights_a),
            is_active=False,
        )
    )
    store.add(
        _record(
            record_id="b",
            threshold=0.99,
            weights_path=str(weights_b),
            is_active=True,
        )
    )

    resolution = resolve_active_model(
        "anomaly_detection",
        "patchwork",
        manifest=manifest,
        thresholds=thresholds,
        base_dir=tmp_path,
    )
    assert resolution.source == "manifest"
    assert resolution.record_id == "b"
    assert resolution.weights_path == weights_b
    assert resolution.threshold == pytest.approx(0.99)


def test_resolve_active_model_falls_back_to_legacy_weights(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    manifest = models_dir / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    manifest.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")

    legacy = models_dir / "bottle_patchcore.pth"
    legacy.write_bytes(b"legacy")

    resolution = resolve_active_model(
        "anomaly_detection",
        "patchwork",
        manifest=manifest,
        thresholds=thresholds,
        base_dir=tmp_path,
    )
    assert resolution.source == "legacy"
    assert resolution.record_id is None
    assert resolution.weights_path == legacy


def test_resolve_active_model_reads_threshold_from_thresholds_json(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    manifest = models_dir / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    manifest.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")

    legacy = models_dir / "cable_autoencoder.pth"
    legacy.write_bytes(b"legacy")
    write_active_threshold(thresholds, "cable", "autoencoder", 0.123456)

    resolution = resolve_active_model(
        "cable",
        "autoencoder",
        manifest=manifest,
        thresholds=thresholds,
        base_dir=tmp_path,
    )
    assert resolution.source == "legacy"
    assert resolution.weights_path == legacy
    assert resolution.threshold == pytest.approx(0.123456)


def test_set_active_changes_resolved_model(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    manifest = models_dir / "manifest.json"
    thresholds = tmp_path / "thresholds.json"

    first = models_dir / "first.pth"
    second = models_dir / "second.pth"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    store = ModelStore(manifest, thresholds)
    store.add(
        _record(
            record_id="first",
            threshold=0.2,
            weights_path=str(first),
            is_active=True,
        )
    )
    store.add(
        _record(
            record_id="second",
            threshold=0.8,
            weights_path=str(second),
            is_active=False,
        )
    )

    before = resolve_active_model(
        "anomaly_detection",
        "patchwork",
        manifest=manifest,
        thresholds=thresholds,
        base_dir=tmp_path,
    )
    assert before.record_id == "first"

    store.set_active("second")
    after = resolve_active_model(
        "anomaly_detection",
        "patchwork",
        manifest=manifest,
        thresholds=thresholds,
        base_dir=tmp_path,
    )
    assert after.record_id == "second"
    assert after.weights_path == second
    assert after.threshold == pytest.approx(0.8)


def test_store_active_for_key(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    active = _record(
        record_id=str(uuid.uuid4()),
        category="anomaly_detection",
        method="autoencoder",
        threshold=0.5,
        weights_path="models/x/anomaly_detection_autoencoder.pth",
        is_active=True,
    )
    store.add(active)
    assert store.active_for_key("anomaly_detection", "autoencoder") == active
    assert store.active_for_key("anomaly_detection", "patchwork") is None

"""Tests for core.models.store (Qt-free)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.models.records import ModelRecord
from core.models.store import ModelStore, ModelStoreError
from core.thresholds import load_thresholds, parse_threshold


def _record(
    *,
    record_id: str | None = None,
    name: str = "gasket_front_v1",
    method: str = "patchcore",
    category: str = "bottle",
    threshold: float = 0.55,
    is_active: bool = False,
    created_at: datetime | None = None,
) -> ModelRecord:
    rid = record_id or str(uuid.uuid4())
    return ModelRecord(
        id=rid,
        name=name,
        method=method,
        category=category,
        created_at=created_at or datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        num_train_images=42,
        threshold=threshold,
        weights_path=f"models/{rid}/weights.bin",
        source_data_path="/data/train/good",
        params={"epochs": 50},
        metrics={"fit_time_s": 12.3},
        is_active=is_active,
    )


def test_model_record_key_uses_module_and_method():
    record = _record(category="anomaly_detection", method="patchwork")
    assert record.key == "anomaly_detection::patchwork"


def test_add_migrates_legacy_module_and_method(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    store.add(_record(record_id="legacy", category="bottle", method="patchcore"))
    saved = store.get("legacy")
    assert saved is not None
    assert saved.category == "anomaly_detection"
    assert saved.method == "patchwork"


def test_add_rejects_duplicate_name(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    store.add(_record(record_id="a", name="Same Name"))
    with pytest.raises(ModelStoreError, match="name already exists"):
        store.add(_record(record_id="b", name="same name"))


def test_add_rejects_non_trainable_module(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    with pytest.raises(ModelStoreError, match="not trainable"):
        store.add(_record(record_id="blob", category="blob_analysis", method="default"))


def test_missing_manifest_yields_empty_store(tmp_path: Path):
    store = ModelStore(tmp_path / "manifest.json", tmp_path / "thresholds.json")
    assert store.list_models() == []


def test_empty_manifest_file_yields_empty_store(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("")
    store = ModelStore(manifest, tmp_path / "thresholds.json")
    assert store.list_models() == []


def test_manifest_round_trip(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)

    first = _record(record_id="abc-123", name="widget_a")
    second = _record(
        record_id="def-456",
        name="widget_b",
        method="autoencoder",
        category="cable",
        threshold=0.88,
    )
    store.add(first)
    store.add(second)

    reloaded = ModelStore(manifest, thresholds)
    models = reloaded.list_models()
    assert [model.id for model in models] == ["abc-123", "def-456"]
    assert models[0].name == "widget_a"
    assert models[1].method == "autoencoder"
    assert models[1].params == {"epochs": 50}


def test_update_and_delete(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest, tmp_path / "thresholds.json")
    record = _record(record_id="keep-me")
    store.add(record)

    record.name = "renamed"
    store.update(record)
    assert store.get("keep-me").name == "renamed"

    store.delete("keep-me")
    assert store.get("keep-me") is None


def test_add_duplicate_id_raises(tmp_path: Path):
    store = ModelStore(tmp_path / "manifest.json", tmp_path / "thresholds.json")
    record = _record(record_id="dup")
    store.add(record)
    with pytest.raises(ModelStoreError, match="already exists"):
        store.add(record)


def test_set_active_flips_flags_within_key_only(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)

    patch_a = _record(record_id="a", name="patch_a", method="patchcore", category="bottle")
    patch_b = _record(record_id="b", name="patch_b", method="patchcore", category="bottle")
    auto_c = _record(
        record_id="c",
        name="auto_c",
        method="autoencoder",
        category="bottle",
        threshold=0.77,
        is_active=True,
    )
    store.add(patch_a)
    store.add(patch_b)
    store.add(auto_c)

    store.set_active("a")

    assert store.get("a").is_active is True
    assert store.get("b").is_active is False
    assert store.get("c").is_active is True

    data = load_thresholds(thresholds)
    assert parse_threshold(data, "anomaly_detection", "patchwork") == pytest.approx(0.55)
    assert parse_threshold(data, "anomaly_detection", "autoencoder") is None


def test_set_active_writes_canonical_threshold_key(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    record = _record(
        record_id="active-1",
        category="anomaly_detection",
        method="patchwork",
        threshold=0.123456,
    )
    store.add(record)

    store.set_active("active-1")

    payload = json.loads(thresholds.read_text(encoding="utf-8"))
    assert payload["anomaly_detection::patchwork"] == {"threshold": pytest.approx(0.123456)}


def test_set_active_unknown_id_raises(tmp_path: Path):
    store = ModelStore(tmp_path / "manifest.json", tmp_path / "thresholds.json")
    with pytest.raises(KeyError):
        store.set_active("missing")

"""Tests for model preset mapping (Qt-free)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.models.presets import (
    format_model_preset,
    list_model_presets,
    preset_display_name,
    preset_record_id,
    resolve_record_for_preset,
    tool_inference_label,
)
from core.models.records import ModelRecord
from core.models.store import ModelStore


def _record(
    *,
    record_id: str,
    name: str = "AD_Patchwork_Bottle",
    category: str = "bottle",
    method: str = "patchcore",
    weights_path: str,
    is_active: bool = True,
) -> ModelRecord:
    return ModelRecord(
        id=record_id,
        name=name,
        method=method,
        category=category,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=10,
        threshold=0.5,
        weights_path=weights_path,
        source_data_path=None,
        params={},
        metrics={},
        is_active=is_active,
    )


def test_list_model_presets_reads_manifest(tmp_path: Path):
    manifest = tmp_path / "models" / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    weights = tmp_path / "models" / "abc" / "bottle_patchcore.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"x")

    store = ModelStore(manifest, thresholds)
    record = _record(record_id="abc", weights_path=str(weights))
    store.add(record)

    presets = list_model_presets(store=store)
    assert presets == [format_model_preset(record)]
    assert preset_display_name(presets[0]) == "AD_Patchwork_Bottle"
    assert preset_record_id(presets[0]) == "abc"


def test_resolve_record_for_preset_by_id(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    record = _record(record_id="rid-1", weights_path="models/rid-1/w.pth")
    store.add(record)

    preset = format_model_preset(record)
    resolved = resolve_record_for_preset(preset, store=store)
    assert resolved is record


def test_resolve_legacy_category_method_uses_active_record(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    inactive = _record(
        record_id="old",
        name="old_model",
        weights_path="models/old/w.pth",
        is_active=False,
    )
    active = _record(
        record_id="new",
        name="new_model",
        weights_path="models/new/w.pth",
        is_active=True,
    )
    store.add(inactive)
    store.add(active)

    resolved = resolve_record_for_preset("bottle::patchcore", store=store)
    assert resolved is not None
    assert resolved.id == "new"


def test_tool_inference_label_hides_internal_preset_id(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    record = _record(record_id="rid-1", name="My Display Name", weights_path="w.pth")
    store.add(record)
    preset = format_model_preset(record)

    assert tool_inference_label("AnomalyDetection", preset, store=store) == "My Display Name"
    assert preset_display_name(preset, store=store) == "My Display Name"

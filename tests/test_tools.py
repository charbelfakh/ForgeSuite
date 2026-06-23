"""Unit tests for tool registry and adapters (no Qt)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core import NormRect, run_batch
from core.tools.base import ToolLoadContext
from core.tools.dummy_tool import DummyTool
from datetime import datetime, timezone
from unittest.mock import patch

from core.models.presets import format_model_preset
from core.models.records import ModelRecord
from core.models.store import ModelStore
from core.tools.forgevision_tool import ForgeVisionTool, parse_preset
from core.tools.registry import AVAILABLE_TOOLS, get_tool


def _solid_bgr(h: int, w: int, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_registry_contains_forgevision_and_dummy():
    assert "AnomalyDetection" in AVAILABLE_TOOLS
    assert "BlobAnalysis" in AVAILABLE_TOOLS
    assert get_tool("ForgeVision").name == "AnomalyDetection"
    assert "Dummy" in AVAILABLE_TOOLS


def test_get_tool_returns_adapter():
    tool = get_tool("Dummy")
    assert tool.name == "Dummy"
    assert tool.list_presets() == ["default"]


def test_get_tool_unknown_raises():
    with pytest.raises(KeyError, match="Unknown tool"):
        get_tool("NotATool")


def test_forgevision_parse_preset_from_model_record(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    record = ModelRecord(
        id="abc",
        name="my_model",
        method="patchcore",
        category="bottle",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=1,
        threshold=0.5,
        weights_path="models/abc/w.pth",
        source_data_path=None,
        params={},
        metrics={},
        is_active=True,
    )
    store.add(record)
    preset = format_model_preset(record)
    with patch("core.models.presets.default_store", return_value=store):
        assert parse_preset(preset) == ("anomaly_detection", "patchwork")


def test_forgevision_parse_preset_legacy_key():
    assert parse_preset("bottle::patchcore") == ("anomaly_detection", "patchwork")


def test_forgevision_list_presets_uses_models_tab_manifest(tmp_path: Path):
    manifest = tmp_path / "models" / "manifest.json"
    thresholds = tmp_path / "thresholds.json"
    store = ModelStore(manifest, thresholds)
    store.add(
        ModelRecord(
            id="train-1",
            name="AD_Patchwork_Bottle",
            method="patchcore",
            category="bottle",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            num_train_images=3,
            threshold=0.52,
            weights_path=str(tmp_path / "w.pth"),
            source_data_path=None,
            params={},
            metrics={},
            is_active=True,
        )
    )
    with patch("core.models.presets.default_store", return_value=store):
        presets = ForgeVisionTool().list_presets()
    assert presets == ["AD_Patchwork_Bottle|train-1"]


def test_all_tools_share_unified_load_signature():
    from inspect import signature

    from core.tools.registry import (
        ANOMALY_DETECTION_TOOL,
        BLOB_ANALYSIS_TOOL,
        TEMPLATE_MATCHING_TOOL,
        get_tool,
    )

    for name in (
        ANOMALY_DETECTION_TOOL,
        BLOB_ANALYSIS_TOOL,
        TEMPLATE_MATCHING_TOOL,
        "Dummy",
    ):
        tool = get_tool(name)
        params = list(signature(tool.load).parameters.keys())
        assert params == ["ctx"], f"{name}.load parameters: {params}"


def test_dummy_tool_load_and_infer():
    loaded = DummyTool().load(ToolLoadContext.from_preset("default"))
    bgr = _solid_bgr(32, 32)
    score, heatmap = loaded.infer(bgr)
    assert 0.0 <= score <= 1.0
    assert heatmap.shape == (32, 32)


def test_run_batch_with_dummy_tool_via_registry(tmp_path: Path):
    img_path = tmp_path / "img.png"
    cv2.imwrite(str(img_path), _solid_bgr(48, 48))

    loaded = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    rois = [NormRect(0.1, 0.1, 0.5, 0.5)]
    outcome = run_batch(loaded, [str(img_path)], rois, 0.99, use_dummy=False)

    assert len(outcome.results) == 1
    assert outcome.results[0].path == str(img_path)
    assert isinstance(outcome.results[0].worst_score, float)
    assert outcome.cancelled is False

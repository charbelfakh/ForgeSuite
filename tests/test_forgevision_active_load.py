"""Tests that ForgeVisionTool.load uses trained model records."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.models.records import ModelRecord
from core.tools.base import ToolLoadContext
from core.tools.forgevision_tool import ForgeVisionTool


def _record(weights_path: Path, *, record_id: str = "rid-1") -> ModelRecord:
    return ModelRecord(
        id=record_id,
        name="AD_Patchwork_Bottle",
        method="patchwork",
        category="anomaly_detection",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=1,
        threshold=0.42,
        weights_path=str(weights_path),
        source_data_path=None,
        params={},
        metrics={},
        is_active=True,
    )


def test_forgevision_tool_load_passes_record_weights_to_adapter(tmp_path: Path):
    weights = tmp_path / "active.pth"
    weights.write_bytes(b"checkpoint")
    record = _record(weights)
    preset = f"{record.name}|{record.id}"

    adapter_instance = MagicMock()
    adapter_instance.image_size = 256
    adapter_instance.load.return_value = (weights, 0.42)

    with patch("core.models.presets.resolve_record_for_preset", return_value=record):
        with patch("core.tools.forgevision_tool.ForgeVisionAdapter", return_value=adapter_instance):
            loaded = ForgeVisionTool().load(ToolLoadContext.from_preset(preset))

    adapter_instance.load.assert_called_once_with(
        "anomaly_detection",
        "patchcore",
        weights_path=weights,
        threshold=0.42,
    )
    assert loaded.default_threshold == pytest.approx(0.42)

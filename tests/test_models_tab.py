"""Headless tests for Models tab table model (requires PySide6)."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("PySide6") is None,
    reason="PySide6 not installed",
)


@pytest.fixture(scope="module")
def qapp():
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _record(**overrides):
    from core.models.records import ModelRecord

    defaults = dict(
        id="id-1",
        name="gasket_front_v1",
        method="patchcore",
        category="bottle",
        created_at=datetime(2026, 3, 1, 14, 30, tzinfo=timezone.utc),
        num_train_images=42,
        threshold=0.123456,
        weights_path="models/id-1/bottle_patchcore.pth",
        source_data_path=r"C:\data\good",
        params={},
        metrics={},
        is_active=True,
    )
    defaults.update(overrides)
    return ModelRecord(**defaults)


def test_model_table_model_row_count_and_headers(qapp):
    from PySide6.QtCore import Qt

    from ui.models_tab import COLUMNS, ModelTableModel

    model = ModelTableModel()
    assert model.rowCount() == 0
    assert model.columnCount() == len(COLUMNS)
    assert model.headerData(0, Qt.Horizontal) == "Name"
    assert model.headerData(9, Qt.Horizontal) == "Active"


def test_model_table_model_data_from_records(qapp, tmp_path):
    from PySide6.QtCore import Qt

    from ui.models_tab import ModelTableModel
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    active = _record(is_active=True, category="anomaly_detection", method="patchwork")
    inactive = _record(id="id-2", name="other", is_active=False)
    vm = ModelsTabViewModel(models_root_path=tmp_path)
    model = ModelTableModel()
    model.bind_view_model(vm)
    model.set_records([active, inactive])

    assert model.rowCount() == 2
    assert model.record_at(0) is active
    assert model.data(model.index(0, 0), Qt.DisplayRole) == "gasket_front_v1"
    assert model.data(model.index(0, 1), Qt.DisplayRole) == "Anomaly Detection"
    assert model.data(model.index(0, 2), Qt.DisplayRole) == "Patchwork"
    assert model.data(model.index(0, 3), Qt.DisplayRole) == "Detect"
    assert model.data(model.index(0, 5), Qt.DisplayRole) == "42"
    assert model.data(model.index(0, 6), Qt.DisplayRole) == ""
    assert model.data(model.index(0, 8), Qt.DisplayRole) == "0.123456"
    assert model.data(model.index(0, 9), Qt.DisplayRole) == "Yes"
    assert model.data(model.index(1, 9), Qt.DisplayRole) == ""

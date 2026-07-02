"""Unit tests for ModelsTabViewModel (no widgets)."""

from __future__ import annotations

import importlib.util
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from core.models.records import ModelRecord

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


class _SignalSpy:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def on_signal(self, *args) -> None:
        self.calls.append(args)


def _record(
    *,
    record_id: str | None = None,
    name: str = "widget_a",
    method: str = "patchwork",
    category: str = "anomaly_detection",
    is_active: bool = False,
) -> "ModelRecord":
    from core.models.records import ModelRecord

    rid = record_id or str(uuid.uuid4())
    return ModelRecord(
        id=rid,
        name=name,
        method=method,
        category=category,
        created_at=datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc),
        num_train_images=10,
        threshold=0.5,
        weights_path=f"models/{rid}/weights.bin",
        source_data_path="/data/good",
        params={},
        metrics={},
        is_active=is_active,
    )


def _make_vm(tmp_path: Path):
    from core.models.store import ModelStore
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    store.add(_record(record_id="rec-1", name="alpha"))
    store.add(_record(record_id="rec-2", name="beta", is_active=True))

    vm = ModelsTabViewModel(models_root_path=tmp_path)
    return vm


def test_load_models_emits_models_changed(qapp, tmp_path: Path):
    vm = _make_vm(tmp_path)
    spy = _SignalSpy()
    vm.modelsChanged.connect(spy.on_signal)

    vm.load_models()

    assert len(vm.models) == 2
    assert spy.calls


def test_select_emits_selection_changed(qapp, tmp_path: Path):
    vm = _make_vm(tmp_path)
    spy = _SignalSpy()
    vm.selectionChanged.connect(spy.on_signal)

    vm.select("rec-1")

    assert vm.selected_id == "rec-1"
    assert spy.calls == [("rec-1",)]


def test_set_active_updates_registry_and_emits(qapp, tmp_path: Path):
    vm = _make_vm(tmp_path)
    registry_spy = _SignalSpy()
    active_spy = _SignalSpy()
    vm.registryChanged.connect(registry_spy.on_signal)
    vm.activeChanged.connect(active_spy.on_signal)

    vm.set_active("rec-1")

    active = [record for record in vm.models if record.is_active]
    assert len(active) == 1
    assert active[0].id == "rec-1"
    assert registry_spy.calls
    assert active_spy.calls == [("rec-1",)]


def test_delete_removes_record(qapp, tmp_path: Path):
    vm = _make_vm(tmp_path)
    vm.select("rec-1")
    vm.delete("rec-1")

    assert vm.selected_id is None
    assert len(vm.models) == 1
    assert vm.models[0].id == "rec-2"


def test_train_new_runs_worker_and_finishes(qapp, tmp_path: Path):
    from core.models.records import TrainConfig
    from core.models.trainer import DummyTrainer
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "a.png").write_bytes(b"png")

    finished_spy = _SignalSpy()
    progress_spy = _SignalSpy()
    actions_spy = _SignalSpy()
    vm = ModelsTabViewModel(
        models_root_path=tmp_path / "models",
        trainer_factory=lambda _root: DummyTrainer(tmp_path / "models"),
    )
    vm.trainingFinished.connect(finished_spy.on_signal)
    vm.trainingProgress.connect(progress_spy.on_signal)
    vm.actionsEnabledChanged.connect(actions_spy.on_signal)

    config = TrainConfig(
        name="trained_widget",
        method="patchwork",
        category="anomaly_detection",
        image_paths=[str(images_dir / "a.png")],
        params={"model_id": "new-id"},
    )
    vm.train_new(config, source_path=str(images_dir))

    assert vm.actions_enabled is False
    assert actions_spy.calls == [(False,)]

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not finished_spy.calls:
        qapp.processEvents()
        time.sleep(0.01)

    assert finished_spy.calls
    assert finished_spy.calls[-1][0] is True
    assert not vm.is_training
    assert vm.actions_enabled is True
    assert actions_spy.calls[-1] == (True,)
    assert any(record.name == "trained_widget" for record in vm.models)


def test_train_new_while_busy_emits_error(qapp, tmp_path: Path):
    from unittest.mock import MagicMock

    from core.models.records import TrainConfig
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "a.png").write_bytes(b"png")

    error_spy = _SignalSpy()
    vm = ModelsTabViewModel(models_root_path=tmp_path / "models")
    vm.errorOccurred.connect(error_spy.on_signal)

    busy_thread = MagicMock()
    busy_thread.isRunning.return_value = True
    vm._worker_thread = busy_thread

    config = TrainConfig(
        name="one",
        method="patchwork",
        category="anomaly_detection",
        image_paths=[str(images_dir / "a.png")],
        params={"model_id": "id-1"},
    )
    vm.train_new(config, source_path=str(images_dir))

    assert error_spy.calls
    assert "already in progress" in error_spy.calls[0][0].lower()

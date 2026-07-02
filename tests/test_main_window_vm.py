"""Unit tests for MainWindowViewModel (no widgets)."""

from __future__ import annotations

import importlib.util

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


class _SignalSpy:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def on_signal(self, *args) -> None:
        self.calls.append(args)


def test_registry_changed_invalidates_pipeline_forgevision_cache(qapp, tmp_path):
    from core.tools.base import ToolLoadContext
    from core.tools.registry import ANOMALY_DETECTION_TOOL, get_tool
    from ui.viewmodels.main_window_vm import MainWindowViewModel

    vm = MainWindowViewModel(models_root_path=tmp_path)
    ad_key = (ANOMALY_DETECTION_TOOL, "preset_x")
    vm.pipeline._tool_cache[ad_key] = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    invalidated = _SignalSpy()
    vm.pipeline.forgeVisionInvalidated.connect(invalidated.on_signal)
    vm.models.registryChanged.emit()

    assert ad_key not in vm.pipeline._tool_cache
    assert len(invalidated.calls) == 1


def test_registry_changed_clears_global_model_caches(qapp, tmp_path):
    import core.tools.forgevision_tool as fvt
    import core.tools.object_detection_tool as odt
    from ui.viewmodels.main_window_vm import MainWindowViewModel

    vm = MainWindowViewModel(models_root_path=tmp_path)
    odt._predictor_cache[("x", 1, 2)] = (odt._YoloPredictor(_model=object()), [])
    fvt._model_cache[("y", 3, 4)] = object()

    vm.models.registryChanged.emit()

    assert odt._predictor_cache == {}
    assert fvt._model_cache == {}


def test_all_model_warm_pairs_maps_modules_to_tools(qapp, monkeypatch):
    from core.models import presets
    from core.tools.registry import ANOMALY_DETECTION_TOOL, OBJECT_DETECTION_TOOL
    from ui.viewmodels.main_window_vm import MainWindowViewModel

    def _fake_list(module_id, **_kwargs):
        return {
            presets.ANOMALY_DETECTION_MODULE: ["anom|1"],
            presets.OBJECT_DETECTION_MODULE: ["det|2", "det|3"],
        }.get(module_id, [])

    monkeypatch.setattr(presets, "list_presets_for_module", _fake_list)

    pairs = MainWindowViewModel._all_model_warm_pairs()
    assert pairs == [
        (ANOMALY_DETECTION_TOOL, "anom|1"),
        (OBJECT_DETECTION_TOOL, "det|2"),
        (OBJECT_DETECTION_TOOL, "det|3"),
    ]


def test_begin_model_warmup_skipped_in_dummy_build(qapp, tmp_path, monkeypatch):
    import core
    from ui.viewmodels.main_window_vm import MainWindowViewModel

    monkeypatch.setattr(core, "USE_DUMMY", True)
    vm = MainWindowViewModel(models_root_path=tmp_path)
    vm._begin_model_warmup()
    assert vm._model_warmup is None


def test_initial_status_message(qapp):
    from ui.viewmodels.main_window_vm import INITIAL_STATUS_MESSAGE, MainWindowViewModel

    vm = MainWindowViewModel()
    assert vm.initial_status_message() == INITIAL_STATUS_MESSAGE
    assert "Pipeline" in vm.initial_status_message()


def test_drain_workers_waits_on_running_threads(qapp):
    from ui.viewmodels.main_window_vm import MainWindowViewModel

    class _Worker:
        def __init__(self) -> None:
            self._running = True
            self.wait_calls: list[int] = []
            self.shutdown_calls: list[int] = []

        def isRunning(self) -> bool:
            return self._running

        def shutdown(self, *, timeout_ms: int = 5000) -> None:
            self.shutdown_calls.append(timeout_ms)
            self._running = False

        def wait(self, timeout_ms: int) -> None:
            self.wait_calls.append(timeout_ms)
            self._running = False

    vm = MainWindowViewModel()
    worker = _Worker()
    vm.pipeline._run_worker = worker  # type: ignore[assignment]

    vm.drain_workers(timeout_ms=2500)

    assert worker.shutdown_calls == [2500]


def test_exposes_child_view_models(qapp, tmp_path):
    from ui.viewmodels.main_window_vm import MainWindowViewModel
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = MainWindowViewModel(models_root_path=tmp_path)
    assert isinstance(vm.models, ModelsTabViewModel)
    assert isinstance(vm.pipeline, PipelineViewModel)
    assert vm.models.parent() is vm
    assert vm.pipeline.parent() is vm


def test_child_status_messages_surface_on_shell(qapp, tmp_path):
    from ui.viewmodels.main_window_vm import MainWindowViewModel
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    models = ModelsTabViewModel(models_root_path=tmp_path)
    pipeline = PipelineViewModel()
    shell = MainWindowViewModel(models=models, pipeline=pipeline)
    status_spy = _SignalSpy()
    shell.statusMessageChanged.connect(status_spy.on_signal)

    models.statusMessage.emit("  Models status  ")
    pipeline.statusMessage.emit("Pipeline status")
    pipeline.warningMessage.emit("Pipeline warning")

    assert status_spy.calls == [
        ("Models status",),
        ("Pipeline status",),
        ("Pipeline warning",),
    ]


def test_set_current_tab_emits_tab_changed(qapp):
    from ui.viewmodels.main_window_vm import (
        TAB_MODELS,
        TAB_PIPELINE,
        MainWindowViewModel,
    )

    vm = MainWindowViewModel()
    tab_spy = _SignalSpy()
    vm.tabChanged.connect(tab_spy.on_signal)

    vm.set_current_tab(TAB_PIPELINE)
    assert tab_spy.calls == []

    vm.set_current_tab(TAB_MODELS)
    assert tab_spy.calls == [(TAB_MODELS,)]
    assert vm.current_tab_index == TAB_MODELS

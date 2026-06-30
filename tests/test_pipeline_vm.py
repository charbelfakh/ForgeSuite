"""Unit tests for PipelineViewModel (no widgets)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("PySide6") is None,
    reason="PySide6 not installed",
)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


class _SignalSpy:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def on_signal(self, *args) -> None:
        self.calls.append(args)


def _minimal_run_request(
    *,
    has_source: bool = True,
    tool_loaded: bool = True,
    image_path: str | None = None,
):
    from core.pipeline.serialization import SerializedEdge, SerializedNode
    from core.tools.base import ToolLoadContext
    from core.tools.registry import get_tool
    from ui.viewmodels.pipeline_vm import PipelineRunRequest, ToolInferenceSnapshot

    dummy = (
        get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
        if tool_loaded
        else None
    )
    nodes = []
    edges = []
    known_ids: set[str] = set()
    tool_nodes = []

    if has_source:
        path = image_path or r"C:\missing.png"
        nodes.append(
            SerializedNode(
                "src_1",
                "SourceImageNode",
                0.0,
                0.0,
                {"source_mode": "file", "image_path": path},
            )
        )
        known_ids.add("src_1")

    nodes.append(
        SerializedNode(
            "infer_1",
            "ToolInferenceNode",
            100.0,
            0.0,
            {"tool": "Dummy", "preset": "default"},
        )
    )
    known_ids.add("infer_1")
    if has_source:
        edges.append(SerializedEdge("src_1", "image", "infer_1", "image"))

    tool_nodes.append(
        ToolInferenceSnapshot(
            node_id="infer_1",
            tool="Dummy",
            preset="default",
            load_state="loaded" if tool_loaded else "not_loaded",
            loaded_tool=dummy,
        )
    )
    return PipelineRunRequest(
        nodes=nodes,
        edges=edges,
        has_source_node=has_source,
        tool_nodes=tool_nodes,
        known_node_ids=known_ids,
    )


def test_start_run_rejects_when_no_source_node(qapp):
    from core.pipeline.serialization import SerializedNode
    from core.tools.base import ToolLoadContext
    from core.tools.registry import get_tool
    from ui.viewmodels.pipeline_vm import (
        PipelineRunRequest,
        PipelineViewModel,
        ToolInferenceSnapshot,
    )

    vm = PipelineViewModel()
    errors = _SignalSpy()
    vm.errorMessage.connect(errors.on_signal)

    dummy = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    request = PipelineRunRequest(
        nodes=[
            SerializedNode(
                "infer_1",
                "ToolInferenceNode",
                0.0,
                0.0,
                {"tool": "Dummy", "preset": "default"},
            ),
        ],
        edges=[],
        has_source_node=False,
        tool_nodes=[
            ToolInferenceSnapshot(
                node_id="infer_1",
                tool="Dummy",
                preset="default",
                load_state="loaded",
                loaded_tool=dummy,
            )
        ],
        known_node_ids={"infer_1"},
    )
    vm.start_run(request)

    assert len(errors.calls) == 1
    assert "No source" in errors.calls[0][0]


def test_start_run_rejects_unknown_target(qapp, tmp_path):
    import cv2

    from ui.viewmodels.pipeline_vm import PipelineViewModel

    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.zeros((4, 4, 3), dtype=np.uint8))

    vm = PipelineViewModel()
    warnings = _SignalSpy()
    vm.warningMessage.connect(warnings.on_signal)

    request = _minimal_run_request(image_path=str(img_path))
    request.target_node_id = "missing"
    vm.start_run(request)

    assert len(warnings.calls) == 1
    assert "missing" in warnings.calls[0][0]


def test_start_run_rejects_unloaded_tool(qapp, tmp_path):
    import cv2

    from ui.viewmodels.pipeline_vm import PipelineViewModel

    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.zeros((4, 4, 3), dtype=np.uint8))

    vm = PipelineViewModel()
    errors = _SignalSpy()
    vm.errorMessage.connect(errors.on_signal)

    request = _minimal_run_request(tool_loaded=False, image_path=str(img_path))
    vm.start_run(request)

    assert len(errors.calls) == 1
    assert "infer_1" in errors.calls[0][0]
    assert "model" in errors.calls[0][0].lower()


def test_start_run_busy_guard(qapp):
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._run_worker._busy = True  # simulate active pipeline job

    warnings = _SignalSpy()
    vm.warningMessage.connect(warnings.on_signal)
    started = vm.start_run(_minimal_run_request())

    assert started is False
    assert len(warnings.calls) == 1
    assert "already running" in warnings.calls[0][0].lower()


def test_request_tool_load_uses_cache(qapp):
    from core.tools.base import ToolLoadContext
    from core.tools.registry import get_tool
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    loaded = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    vm._tool_cache[("Dummy", "default")] = loaded

    loaded_spy = _SignalSpy()
    output_spy = _SignalSpy()
    vm.toolLoaded.connect(loaded_spy.on_signal)
    vm.outputMessage.connect(output_spy.on_signal)

    vm.request_tool_load("infer_a", "Dummy", "default")

    assert len(loaded_spy.calls) == 1
    assert loaded_spy.calls[0][0] == "infer_a"
    assert loaded_spy.calls[0][3] is loaded
    assert any("ready" in call[0].lower() for call in output_spy.calls)


def test_invalidate_forgevision_models_clears_anomaly_cache(qapp):
    from core.tools.base import ToolLoadContext
    from core.tools.registry import ANOMALY_DETECTION_TOOL, get_tool
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    ad_key = (ANOMALY_DETECTION_TOOL, "preset_a")
    other_key = ("Dummy", "default")
    vm._tool_cache[ad_key] = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    vm._tool_cache[other_key] = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))

    invalidated = _SignalSpy()
    vm.forgeVisionInvalidated.connect(invalidated.on_signal)
    vm.invalidate_forgevision_models()

    assert ad_key not in vm._tool_cache
    assert other_key in vm._tool_cache
    assert len(invalidated.calls) == 1


def test_result_for_node_after_outputs(qapp):
    from core.pipeline.serialization import SerializedEdge, SerializedNode
    from core.pipeline.types import PipelineValue
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._last_nodes = [
        SerializedNode("infer_1", "ToolInferenceNode", 0.0, 0.0, {}),
    ]
    vm._last_edges = []
    vm._node_outputs["infer_1"] = {"score": PipelineValue("score", 0.42)}

    view = vm.result_for_node("infer_1")
    assert view is not None
    assert view.kind == "text"
    assert "0.420000" in (view.text or "")


def test_refresh_result_after_run_emits_result_changed(qapp):
    from core.pipeline.serialization import SerializedEdge, SerializedNode
    from core.pipeline.types import PipelineValue
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._last_nodes = [
        SerializedNode("infer_1", "ToolInferenceNode", 0.0, 0.0, {}),
    ]
    vm._last_edges = []
    vm._node_outputs["infer_1"] = {"score": PipelineValue("score", 0.5)}
    vm._run_target_node_id = "infer_1"

    spy = _SignalSpy()
    vm.resultChanged.connect(spy.on_signal)
    vm.refresh_result_after_run()

    assert len(spy.calls) == 1
    assert spy.calls[0][0].kind == "text"


def test_resolve_source_images_raises_pipeline_graph_error(qapp, tmp_path):
    import cv2

    from ui.viewmodels.pipeline_vm import PipelineViewModel

    img_path = tmp_path / "ok.png"
    cv2.imwrite(str(img_path), np.zeros((4, 4, 3), dtype=np.uint8))

    vm = PipelineViewModel()
    images = vm.resolve_source_images(
        [
            ("src_ok", {"source_mode": "file", "image_path": str(img_path)}),
        ]
    )
    assert "src_ok" in images

    with pytest.raises(Exception) as exc_info:
        vm.resolve_source_images(
            [("src_bad", {"source_mode": "file", "image_path": str(tmp_path / "nope.png")})]
        )
    assert "SourceImageNode" in str(exc_info.value)


def test_clear_result_emits_none_kind(qapp):
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    spy = _SignalSpy()
    vm.resultChanged.connect(spy.on_signal)
    vm.clear_result()

    assert spy.calls[0][0].kind == "none"


def test_select_result_emits_result_changed(qapp):
    from core.pipeline.serialization import SerializedNode
    from core.pipeline.types import PipelineValue
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._last_nodes = [
        SerializedNode("infer_1", "ToolInferenceNode", 0.0, 0.0, {}),
    ]
    vm._last_edges = []
    vm._node_outputs["infer_1"] = {"score": PipelineValue("score", 0.75)}

    selected_spy = _SignalSpy()
    result_spy = _SignalSpy()
    vm.resultSelected.connect(selected_spy.on_signal)
    vm.resultChanged.connect(result_spy.on_signal)

    vm.select_result("infer_1")

    assert vm.selected_result_node_id == "infer_1"
    assert selected_spy.calls == [("infer_1",)]
    assert len(result_spy.calls) == 1
    assert result_spy.calls[0][0].kind == "text"


def test_node_failure_emits_failed_state_without_crash(qapp):
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    state_spy = _SignalSpy()
    error_spy = _SignalSpy()
    vm.nodeStateChanged.connect(state_spy.on_signal)
    vm.errorOccurred.connect(error_spy.on_signal)

    vm._on_node_failed("infer_1", "RuntimeError: boom")

    assert state_spy.calls[0][0].state == "failed"
    assert "infer_1" in error_spy.calls[0][0]


def test_run_populates_timing_and_emits_signals(qapp):
    from core.pipeline.executor import PipelineExecutionResult
    from core.pipeline.types import PipelineValue
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    timing_spy = _SignalSpy()
    total_spy = _SignalSpy()
    vm.nodeTimingUpdated.connect(timing_spy.on_signal)
    vm.totalRuntimeUpdated.connect(total_spy.on_signal)

    vm._on_node_finished(
        "infer_1",
        {"score": PipelineValue("score", 0.5)},
        last_run_ms=12.5,
    )
    result = PipelineExecutionResult()
    result.node_run_ms = {"src_1": 1.0, "crop_1": 2.0, "infer_1": 12.5}
    result.total_last_run_ms = 15.5
    vm._on_run_finished(result)

    assert any(call[0] == "infer_1" and call[1] == 12.5 for call in timing_spy.calls)
    assert total_spy.calls[-1][0] == 15.5
    assert vm.total_runtime_ms == 15.5
    assert vm.node_timings["infer_1"] == 12.5

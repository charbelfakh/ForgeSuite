"""Integration tests for pipeline auto-run (folder + file sources)."""

from __future__ import annotations

import importlib.util
import time

import cv2
import numpy as np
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


def _process_until(qapp, predicate, *, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _build_minimal_pipeline(window, *, source_config: dict) -> None:
    from PySide6.QtCore import QPointF

    src = window.scene.create_node(
        "SourceImageNode",
        QPointF(0, 0),
        node_id="src_1",
        config=source_config,
    )
    infer = window.scene.create_node(
        "ToolInferenceNode",
        QPointF(200, 0),
        node_id="infer_1",
        config={"tool": "Dummy", "preset": "default"},
    )
    window.scene.connect_ports(src, "image", infer, "image")
    window._wire_node(src)
    window._wire_node(infer)


def test_auto_run_folder_cycles_all_images(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr("core.USE_DUMMY", True)
    monkeypatch.setattr("ui.pipeline.canvas.USE_DUMMY", True)
    monkeypatch.setattr("ui.viewmodels.pipeline_vm.USE_DUMMY", True)

    for index in range(3):
        cv2.imwrite(
            str(tmp_path / f"img{index}.png"),
            np.full((8, 8, 3), index * 40, dtype=np.uint8),
        )

    from ui.app_settings import AppSettings, create_settings
    from ui.pipeline.pipeline_window import PipelineWindow
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._ensure_run_worker_started()
    messages: list[str] = []
    # Isolated settings so a persisted pipeline workspace can't pre-populate the
    # canvas and collide with the node ids this test creates.
    app_settings = AppSettings(create_settings(str(tmp_path)))
    window = PipelineWindow(
        status_callback=messages.append, view_model=vm, app_settings=app_settings
    )
    _build_minimal_pipeline(
        window,
        source_config={
            "source_mode": "folder",
            "folder": str(tmp_path),
            "index": 0,
        },
    )

    window.on_auto_run_pipeline()
    assert window._auto_run_active

    finished = _process_until(
        qapp,
        lambda: not window._auto_run_active and not vm.is_running,
    )
    assert finished, f"auto-run did not finish; messages={messages!r}"
    assert vm.run_sequence == 3, f"expected 3 runs, got {vm.run_sequence}"
    assert any("Auto run complete" in msg for msg in messages), messages


def test_auto_run_single_file_runs_once(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr("core.USE_DUMMY", True)
    monkeypatch.setattr("ui.pipeline.canvas.USE_DUMMY", True)
    monkeypatch.setattr("ui.viewmodels.pipeline_vm.USE_DUMMY", True)

    image_path = tmp_path / "one.png"
    cv2.imwrite(str(image_path), np.zeros((8, 8, 3), dtype=np.uint8))

    from ui.app_settings import AppSettings, create_settings
    from ui.pipeline.pipeline_window import PipelineWindow
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    vm._ensure_run_worker_started()
    messages: list[str] = []
    # Isolated settings so a persisted pipeline workspace can't pre-populate the
    # canvas and collide with the node ids this test creates.
    app_settings = AppSettings(create_settings(str(tmp_path)))
    window = PipelineWindow(
        status_callback=messages.append, view_model=vm, app_settings=app_settings
    )
    _build_minimal_pipeline(
        window,
        source_config={
            "source_mode": "file",
            "image_path": str(image_path),
        },
    )

    window.on_auto_run_pipeline()
    finished = _process_until(
        qapp,
        lambda: not window._auto_run_active and not vm.is_running,
    )
    assert finished, f"auto-run did not finish; messages={messages!r}"
    assert vm.run_sequence == 1
    assert any("Auto run complete" in msg for msg in messages), messages

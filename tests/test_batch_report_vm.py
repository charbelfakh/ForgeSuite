"""Tests for BatchReportViewModel (Qt-free methods + one threaded run)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import Node, SourceImageNode
from core.pipeline.types import PipelineValue


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


class _BrightnessVerdictNode(Node):
    def __init__(self, node_id: str = "verdict") -> None:
        super().__init__(
            node_id, "Brightness Verdict", {"image": "image"}, {"verdict": "verdict"}
        )

    def run(self, inputs):
        mean = float(np.asarray(inputs["image"].data).mean())
        return {"verdict": PipelineValue("verdict", mean > 50.0)}


def _build_graph() -> PipelineGraph:
    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", np.zeros((4, 4, 3), dtype=np.uint8)))
    graph.add_node(_BrightnessVerdictNode("verdict"))
    graph.add_edge(Edge("src", "image", "verdict", "image"))
    return graph


def _write_image(path: Path, value: int) -> None:
    assert cv2.imwrite(str(path), np.full((8, 8, 3), value, dtype=np.uint8))


def test_vm_discover_images(qapp, tmp_path: Path):
    from ui.viewmodels.batch_report_vm import BatchReportViewModel

    _write_image(tmp_path / "a.png", 100)
    _write_image(tmp_path / "b.png", 100)
    vm = BatchReportViewModel()
    assert [Path(p).name for p in vm.discover_images(tmp_path)] == ["a.png", "b.png"]


def test_vm_export_report_csv(qapp, tmp_path: Path):
    from core.pipeline.batch import run_pipeline_batch
    from ui.viewmodels.batch_report_vm import BatchReportViewModel

    src = tmp_path / "imgs"
    src.mkdir()
    _write_image(src / "a.png", 200)
    _write_image(src / "b.png", 10)
    vm = BatchReportViewModel()
    outcome = run_pipeline_batch(_build_graph(), vm.discover_images(src))

    artifacts = vm.export_report(outcome, tmp_path / "out", {"tool": "Pipeline"})
    assert Path(artifacts["csv"]).is_file()
    assert Path(artifacts["manifest"]).is_file()


def test_vm_export_report_pdf_soft_skips_without_reportlab(qapp, tmp_path: Path, monkeypatch):
    import builtins

    from core.pipeline.batch import run_pipeline_batch
    from ui.viewmodels.batch_report_vm import BatchReportViewModel

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "reportlab" or name.startswith("reportlab."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    src = tmp_path / "imgs"
    src.mkdir()
    _write_image(src / "a.png", 200)
    vm = BatchReportViewModel()
    outcome = run_pipeline_batch(_build_graph(), vm.discover_images(src))

    artifacts = vm.export_report(outcome, tmp_path / "out", {"tool": "Pipeline"}, write_pdf=True)
    # CSV/manifest still written; PDF recorded as skipped rather than raising.
    assert Path(artifacts["csv"]).is_file()
    assert "pdf_error" in artifacts
    assert "pdf" not in artifacts


def test_vm_threaded_batch_run_emits_finished(qapp, tmp_path: Path):
    from ui.viewmodels.batch_report_vm import BatchReportViewModel

    for i, value in enumerate((200, 10, 180)):
        _write_image(tmp_path / f"img{i}.png", value)
    paths = sorted(str(p) for p in tmp_path.glob("*.png"))

    vm = BatchReportViewModel()
    received: list[object] = []
    vm.finished.connect(lambda outcome: received.append(outcome))

    vm.start_batch(_build_graph(), paths)
    worker = vm._worker
    assert worker is not None
    # Block until the worker thread's run() completes, then flush queued signals.
    worker.wait(5000)
    for _ in range(100):
        qapp.processEvents()
        if received:
            break
    assert received, "batch finished signal not received"
    outcome = received[0]
    assert len(outcome.results) == 3
    assert not vm.is_running()

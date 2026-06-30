"""Tests for the Qt-free batch pipeline runner (core.pipeline.batch)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.pipeline.batch import (
    extract_pipeline_verdict,
    list_images_in_folder,
    run_pipeline_batch,
    write_batch_report,
)
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import Node, SourceImageNode
from core.pipeline.types import PipelineValue


class _BrightnessVerdictNode(Node):
    """Test-only node: PASS when mean brightness exceeds a threshold."""

    def __init__(self, node_id: str = "verdict", threshold: float = 50.0) -> None:
        super().__init__(
            node_id,
            "Brightness Verdict",
            {"image": "image"},
            {"verdict": "verdict", "score": "score"},
        )
        self.threshold = threshold

    def run(self, inputs):
        image = inputs["image"].data
        mean = float(np.asarray(image).mean())
        return {
            "verdict": PipelineValue("verdict", mean > self.threshold),
            "score": PipelineValue("score", mean),
        }


def _build_graph() -> PipelineGraph:
    graph = PipelineGraph()
    graph.add_node(SourceImageNode("src", np.zeros((4, 4, 3), dtype=np.uint8)))
    graph.add_node(_BrightnessVerdictNode("verdict"))
    graph.add_edge(Edge("src", "image", "verdict", "image"))
    return graph


def _write_image(path: Path, value: int) -> None:
    img = np.full((8, 8, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


# --- helpers ---------------------------------------------------------------

def test_list_images_in_folder_filters_and_sorts(tmp_path: Path):
    _write_image(tmp_path / "b.png", 100)
    _write_image(tmp_path / "a.png", 100)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    _write_image(tmp_path / "sub" / "deep.png", 100)  # non-recursive

    images = list_images_in_folder(tmp_path)
    assert [Path(p).name for p in images] == ["a.png", "b.png"]


def test_list_images_in_folder_missing_dir_returns_empty(tmp_path: Path):
    assert list_images_in_folder(tmp_path / "nope") == []


def test_extract_pipeline_verdict_all_pass():
    outputs = {
        "v1": {"verdict": PipelineValue("verdict", True)},
        "v2": {"verdict": PipelineValue("verdict", True), "score": PipelineValue("score", 0.3)},
    }
    passed, worst, had = extract_pipeline_verdict(outputs)
    assert passed is True
    assert worst == pytest.approx(0.3)
    assert had is True


def test_extract_pipeline_verdict_any_fail():
    outputs = {
        "v1": {"verdict": PipelineValue("verdict", True)},
        "v2": {"verdict": PipelineValue("verdict", False)},
    }
    passed, _worst, had = extract_pipeline_verdict(outputs)
    assert passed is False
    assert had is True


def test_extract_pipeline_verdict_no_verdict():
    outputs = {"s": {"score": PipelineValue("score", 1.5)}}
    passed, worst, had = extract_pipeline_verdict(outputs)
    assert passed is True  # nothing failed
    assert worst == pytest.approx(1.5)
    assert had is False


# --- batch run -------------------------------------------------------------

def test_run_pipeline_batch_pass_fail_and_skip(tmp_path: Path):
    _write_image(tmp_path / "bright1.png", 200)
    _write_image(tmp_path / "bright2.png", 180)
    _write_image(tmp_path / "dark.png", 10)
    # A corrupt "image" file → unreadable → skipped.
    (tmp_path / "broken.png").write_bytes(b"not really a png")

    paths = sorted(str(p) for p in tmp_path.glob("*.png"))
    progress: list[tuple[int, int]] = []
    rows: list[int] = []
    outcome = run_pipeline_batch(
        _build_graph(),
        paths,
        on_image=lambda i, _r: rows.append(i),
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert outcome.skipped_count == 1  # broken.png
    assert len(outcome.results) == 3
    by_name = {Path(r.path).name: r for r in outcome.results}
    assert by_name["bright1.png"].passed is True
    assert by_name["bright2.png"].passed is True
    assert by_name["dark.png"].passed is False
    assert progress[-1] == (len(paths), len(paths))
    assert rows  # on_image fired for processed images


def test_run_pipeline_batch_cancellation(tmp_path: Path):
    for i in range(3):
        _write_image(tmp_path / f"img{i}.png", 200)
    paths = sorted(str(p) for p in tmp_path.glob("*.png"))

    outcome = run_pipeline_batch(_build_graph(), paths, should_cancel=lambda: True)
    assert outcome.cancelled is True
    assert outcome.results == []


# --- report writing --------------------------------------------------------

def test_write_batch_report_csv_and_manifest(tmp_path: Path):
    src = tmp_path / "imgs"
    src.mkdir()
    _write_image(src / "a.png", 200)
    _write_image(src / "b.png", 10)
    paths = list_images_in_folder(src)
    outcome = run_pipeline_batch(_build_graph(), paths)

    out_dir = tmp_path / "report"
    job_metadata = {"tool": "Pipeline", "preset": "demo", "source_folder": str(src)}
    artifacts = write_batch_report(outcome, out_dir, job_metadata, write_pdf=False)

    assert Path(artifacts["csv"]).is_file()
    manifest = json.loads(Path(artifacts["manifest"]).read_text(encoding="utf-8"))
    assert manifest["summary"]["total_images"] == 2
    assert manifest["summary"]["pass_count"] == 1
    assert manifest["summary"]["defect_count"] == 1


@pytest.mark.skipif(
    importlib.util.find_spec("reportlab") is None,
    reason="reportlab not installed",
)
def test_write_batch_report_pdf_when_reportlab_present(tmp_path: Path):
    src = tmp_path / "imgs"
    src.mkdir()
    _write_image(src / "a.png", 200)
    outcome = run_pipeline_batch(_build_graph(), list_images_in_folder(src))

    out_dir = tmp_path / "report"
    artifacts = write_batch_report(
        outcome, out_dir, {"tool": "Pipeline"}, write_pdf=True
    )
    assert Path(artifacts["pdf"]).is_file()

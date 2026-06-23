"""Tests for pipeline UI-adjacent helpers (no Qt event loop)."""

from __future__ import annotations

import json

import importlib.util
import numpy as np
import pytest


@pytest.fixture(scope="module")
def qapp():
    if importlib.util.find_spec("PySide6") is None:
        pytest.skip("PySide6 not installed")
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


from core import NormRect
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    document_from_dict,
    document_to_dict,
)
from core.pipeline.specs import validate_node_connection
from core.pipeline.types import PipelineTypeError
from core.tools.base import ToolLoadContext
from core.tools.registry import get_tool


def _sample_document() -> PipelineDocument:
    return PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode(
                "src_1",
                "SourceImageNode",
                20.0,
                40.0,
                {"source_mode": "file", "image_path": r"C:\imgs\sample.png"},
            ),
            SerializedNode(
                "crop_1",
                "CropRoiNode",
                240.0,
                40.0,
                {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5},
            ),
            SerializedNode(
                "infer_a",
                "ToolInferenceNode",
                460.0,
                20.0,
                {"tool": "Dummy", "preset": "default"},
            ),
            SerializedNode(
                "infer_b",
                "ToolInferenceNode",
                460.0,
                180.0,
                {"tool": "Dummy", "preset": "default"},
            ),
            SerializedNode(
                "thr_a",
                "ConstantThresholdNode",
                680.0,
                20.0,
                {"threshold": 0.99},
            ),
            SerializedNode(
                "thr_b",
                "ConstantThresholdNode",
                680.0,
                180.0,
                {"threshold": 0.01},
            ),
            SerializedNode(
                "verdict_a",
                "ThresholdVerdictNode",
                900.0,
                20.0,
                {"threshold": 0.99},
            ),
            SerializedNode(
                "verdict_b",
                "ThresholdVerdictNode",
                900.0,
                180.0,
                {"threshold": 0.01},
            ),
            SerializedNode(
                "combine_1",
                "CombineNode",
                1120.0,
                100.0,
                {"mode": "any_defect"},
            ),
        ],
        edges=[
            SerializedEdge("src_1", "image", "crop_1", "image"),
            SerializedEdge("crop_1", "roi_image", "infer_a", "roi_image"),
            SerializedEdge("crop_1", "roi_image", "infer_b", "roi_image"),
            SerializedEdge("infer_a", "score", "verdict_a", "score"),
            SerializedEdge("infer_b", "score", "verdict_b", "score"),
            SerializedEdge("thr_a", "threshold", "verdict_a", "threshold"),
            SerializedEdge("thr_b", "threshold", "verdict_b", "threshold"),
            SerializedEdge("verdict_a", "verdict", "combine_1", "verdict"),
            SerializedEdge("verdict_b", "verdict", "combine_1", "verdict"),
        ],
    )


def test_pipeline_json_round_trip_preserves_structure():
    original = _sample_document()
    payload = document_to_dict(original)
    text = json.dumps(payload, indent=2)
    restored = document_from_dict(json.loads(text))

    assert restored.version == original.version
    assert len(restored.nodes) == len(original.nodes)
    assert len(restored.edges) == len(original.edges)
    for left, right in zip(restored.nodes, original.nodes):
        assert left.id == right.id
        assert left.type == right.type
        assert left.x == pytest.approx(right.x)
        assert left.y == pytest.approx(right.y)
        assert left.config == right.config
    assert [(e.from_node, e.from_port, e.to_node, e.to_port) for e in restored.edges] == [
        (e.from_node, e.from_port, e.to_node, e.to_port) for e in original.edges
    ]


def test_build_runtime_graph_from_saved_document():
    doc = _sample_document()
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy = get_tool("Dummy").load(ToolLoadContext.from_preset("default"))
    graph = build_runtime_graph(
        doc,
        source_image=image,
        loaded_tools={"infer_a": dummy, "infer_b": dummy},
    )
    assert set(graph.nodes) == {node.id for node in doc.nodes}
    assert len(graph.edges) == len(doc.edges)


def test_canvas_json_round_trip_format():
    payload = {
        "version": PIPELINE_VERSION,
        "nodes": [
            {
                "id": "source_1",
                "type": "SourceImageNode",
                "x": 400.0,
                "y": 20.0,
                "config": {"source_mode": "file", "image_path": r"C:\imgs\sample.png"},
            }
        ],
        "edges": [],
    }
    restored = json.loads(json.dumps(payload))
    assert restored["nodes"][0]["config"]["image_path"] == r"C:\imgs\sample.png"


def test_normalize_node_config_migrates_legacy_viewer_source_mode():
    from ui.pipeline.canvas import PipelineCanvasScene

    config = PipelineCanvasScene._normalize_node_config(
        "SourceImageNode",
        {"source_mode": "viewer", "viewer_id": "viewer_1"},
    )
    assert config["source_mode"] == "file"


def test_bgr_with_roi_overlay_draws_on_source():
    import numpy as np

    from core import NormRect
    from ui.pipeline.result_visual import bgr_with_roi_overlay

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    roi = NormRect(0.1, 0.2, 0.5, 0.4)
    out = bgr_with_roi_overlay(bgr, roi)
    assert out.shape == bgr.shape
    assert out.sum() > 0


def test_load_source_from_file(tmp_path):
    import cv2

    from ui.pipeline.source_image import load_source_from_config

    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.zeros((8, 8, 3), dtype=np.uint8))
    bgr = load_source_from_config({"source_mode": "file", "image_path": str(img_path)})
    assert bgr.shape == (8, 8, 3)


def test_load_source_from_folder(tmp_path):
    import cv2

    from ui.pipeline.source_image import load_source_from_config

    for name in ("a.png", "b.png"):
        cv2.imwrite(str(tmp_path / name), np.zeros((4, 4, 3), dtype=np.uint8))
    bgr = load_source_from_config(
        {"source_mode": "folder", "folder": str(tmp_path), "index": 1}
    )
    assert bgr.shape == (4, 4, 3)


def test_filter_document_to_ancestors():
    from ui.pipeline.graph_utils import ancestor_node_ids, filter_document_to_ancestors

    doc = _sample_document()
    allowed = ancestor_node_ids(doc.edges, "infer_a")
    assert "src_1" in allowed
    assert "crop_1" in allowed
    assert "infer_a" in allowed
    assert "combine_1" not in allowed

    filtered = filter_document_to_ancestors(doc, "infer_a")
    assert {node.id for node in filtered.nodes} == allowed
    assert all(
        edge.from_node in allowed and edge.to_node in allowed for edge in filtered.edges
    )


def test_validate_node_connection_accepts_matching_ports():
    validate_node_connection(
        "SourceImageNode", "image", "CropRoiNode", "image"
    )


def test_validate_node_connection_rejects_kind_mismatch():
    with pytest.raises(PipelineTypeError):
        validate_node_connection(
            "SourceImageNode", "image", "ToolInferenceNode", "roi_image"
        )


def test_validate_node_connection_rejects_unknown_port():
    with pytest.raises(PipelineTypeError):
        validate_node_connection(
            "SourceImageNode", "not_a_port", "CropRoiNode", "image"
        )


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_edge_connection_is_selectable_and_has_wide_hit_area(qapp):
    from ui.pipeline.canvas import EDGE_HIT_WIDTH, EdgeGraphicsItem, NodeGraphicsItem, PipelineCanvasScene

    scene = PipelineCanvasScene()
    source = NodeGraphicsItem("src", "SourceImageNode")
    target = NodeGraphicsItem("crop", "CropRoiNode")
    source.setPos(0, 0)
    target.setPos(260, 0)
    scene.addItem(source)
    scene.addItem(target)
    edge = EdgeGraphicsItem(scene, source, "image", target, "image")
    scene.addItem(edge)
    scene._edges = [edge]

    assert edge.flags() & edge.GraphicsItemFlag.ItemIsSelectable
    assert edge.shape().boundingRect().width() >= EDGE_HIT_WIDTH

    edge.setSelected(True)
    assert edge.isSelected()
    scene.delete_selected()
    assert edge not in scene._edges


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_blob_detect_ports_stack_outputs_below_inputs(qapp):
    from ui.pipeline.canvas import NodeGraphicsItem

    detect = NodeGraphicsItem("detect", "BlobDetectNode")
    image_in = detect._input_ports["image"]
    roi_in = detect._input_ports["roi_image"]
    blobs_out = detect._output_ports["blob_list"]
    count_out = detect._output_ports["count"]

    assert image_in.pos().y() < roi_in.pos().y()
    assert roi_in.pos().y() < blobs_out.pos().y()
    assert blobs_out.pos().y() < count_out.pos().y()
    assert image_in.is_input and roi_in.is_input
    assert not blobs_out.is_input and not count_out.is_input


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_single_in_out_nodes_keep_aligned_row(qapp):
    from ui.pipeline.canvas import NodeGraphicsItem

    crop = NodeGraphicsItem("crop", "CropRoiNode")
    assert crop._input_ports["image"].pos().y() == crop._output_ports["roi_image"].pos().y()

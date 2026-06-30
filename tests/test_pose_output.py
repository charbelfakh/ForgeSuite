"""Tests for Output Pose node and palette wiring."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from core.pipeline.executor import execute
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import PoseOutputNode
from core.pipeline.serialization import build_runtime_graph, default_node_config
from core.pipeline.specs import validate_node_connection
from core.template_matching import Pose, format_pose_output
from ui.pipeline.canvas import PALETTE_SECTIONS


def test_palette_sections_include_outputs_group():
    section_titles = [title for title, _node_types in PALETTE_SECTIONS]
    assert "Outputs" in section_titles
    outputs = next(nodes for title, nodes in PALETTE_SECTIONS if title == "Outputs")
    assert outputs == [
        "DisplayOutputNode",
        "ScoreOutputNode",
        "HeatmapOutputNode",
        "BlobOverlayOutputNode",
        "CaliperMeasurementOutputNode",
        "PoseOutputNode",
    ]


def test_validate_template_match_pose_to_pose_output():
    validate_node_connection("TemplateMatchNode", "pose", "PoseOutputNode", "pose")


def test_pose_output_node_passthrough():
    pose = Pose(centroid_norm=(0.25, 0.5), angle_deg=12.5, scale=0.95)
    node = PoseOutputNode("pose_out")
    from core.pipeline.types import PipelineValue

    outputs = node.run({"pose": PipelineValue("pose", pose)})
    assert outputs["pose"].kind == "pose"
    assert outputs["pose"].data == pose


def test_pose_output_node_accepts_none_pose():
    node = PoseOutputNode("pose_out")
    from core.pipeline.types import PipelineValue

    outputs = node.run({"pose": PipelineValue("pose", None)})
    assert outputs["pose"].data is None


def test_format_pose_output_with_and_without_match():
    pose = Pose(centroid_norm=(0.1, 0.2), angle_deg=-15.0, scale=1.05)
    line = format_pose_output("pose_1", pose)
    assert "pose_1" in line
    assert "0.1000" in line
    assert "-15.00" in line
    assert format_pose_output("pose_1", None) == "Output Pose (pose_1) — no match"


def test_pose_output_in_pipeline_run():
    from _helpers import orb_params_for_fixtures, place_template, textured_template
    from core.pipeline.serialization import (
        PIPELINE_VERSION,
        PipelineDocument,
        SerializedEdge,
        SerializedNode,
    )
    from core.template_matching import encode_image_b64

    template = textured_template(60)
    scene = place_template(np.zeros((200, 200, 3), dtype=np.uint8), template, 70, 70)

    config = default_node_config("TemplateMatchNode")
    config["template_image_b64"] = encode_image_b64(template)
    config["orb_fast_threshold"] = orb_params_for_fixtures().fast_threshold
    config["orb_edge_threshold"] = orb_params_for_fixtures().edge_threshold
    config["min_inliers"] = 4

    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0, 0, {}),
            SerializedNode("match", "TemplateMatchNode", 0, 0, config),
            SerializedNode("pose_out", "PoseOutputNode", 0, 0, {}),
        ],
        edges=[
            SerializedEdge("source", "image", "match", "image"),
            SerializedEdge("match", "pose", "pose_out", "pose"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=scene)
    result = execute(graph)
    pose_value = result.outputs["pose_out"]["pose"]
    assert pose_value.kind == "pose"
    assert pose_value.data is not None
    assert pose_value.data.centroid_norm[0] > 0.0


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


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_output_sink_nodes_only_expose_input_ports(qapp):
    from ui.pipeline.canvas import NODE_WIDTH, OUTPUT_SINK_NODE_TYPES, NodeGraphicsItem

    for node_type in OUTPUT_SINK_NODE_TYPES:
        node = NodeGraphicsItem(node_type.lower(), node_type)
        assert len(node._input_ports) == 1
        assert len(node._output_ports) == 0
        port = next(iter(node._input_ports.values()))
        assert port.is_input
        assert port.pos().x() < NODE_WIDTH / 2


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is None, reason="PySide6 not installed")
def test_pipeline_vm_emits_pose_to_output_terminal(qapp):
    from core.pipeline.serialization import SerializedNode
    from core.pipeline.types import PipelineValue
    from ui.viewmodels.pipeline_vm import PipelineViewModel

    vm = PipelineViewModel()
    spy: list[str] = []
    vm.outputMessage.connect(spy.append)

    pose = Pose(centroid_norm=(0.3, 0.4), angle_deg=5.0, scale=1.0)
    vm._last_nodes = [SerializedNode("pose_out", "PoseOutputNode", 0, 0, {})]
    vm._last_edges = []
    vm._on_node_finished(
        "pose_out",
        {"pose": PipelineValue("pose", pose)},
    )

    assert any("Output Pose" in line and "centroid=" in line for line in spy)

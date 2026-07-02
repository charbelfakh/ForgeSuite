"""Tests for end-module (terminal node) result resolution.

The result panel stacks one result per *end module* — a node with no outgoing
edge — after a full run.
"""

from __future__ import annotations

import numpy as np

from core.pipeline.serialization import SerializedEdge, SerializedNode
from core.pipeline.topology import terminal_node_ids
from core.pipeline.types import PipelineValue
from ui.viewmodels.pipeline_result import resolve_results_for_full_run


def test_terminal_node_ids_are_nodes_without_outgoing_edges():
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("v", "ThresholdVerdictNode", 0.0, 0.0, {"threshold": 0.5}),
        SerializedNode("score", "ScoreOutputNode", 0.0, 0.0, {}),
    ]
    edges = [
        SerializedEdge("src", "image", "v", "score"),
        SerializedEdge("src", "image", "score", "score"),
    ]
    # 'src' feeds two nodes, so only 'v' and 'score' are terminals — in doc order.
    assert terminal_node_ids(nodes, edges) == ["v", "score"]


def test_resolve_results_returns_one_view_per_terminal():
    img = np.full((12, 12, 3), 40, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("blur", "BlurNode", 0.0, 0.0, {}),
        SerializedNode("ct", "ConstantThresholdNode", 0.0, 0.0, {"threshold": 0.5}),
        SerializedNode("score_out", "ScoreOutputNode", 0.0, 0.0, {}),
    ]
    edges = [
        SerializedEdge("src", "image", "blur", "image"),
        SerializedEdge("ct", "threshold", "score_out", "score"),
    ]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "blur": {"image": PipelineValue("image", img)},
        "ct": {"threshold": PipelineValue("threshold", 0.5)},
        "score_out": {"score": PipelineValue("score", 0.9)},
    }
    views = resolve_results_for_full_run(
        nodes=nodes, edges=edges, node_outputs=node_outputs
    )
    # One block per terminal (blur, score_out), in document order; the non-terminal
    # source and threshold nodes do not get their own blocks.
    assert [v.source_node_id for v in views] == ["blur", "score_out"]
    assert views[0].kind == "image"
    assert views[1].kind == "text" and "0.9" in views[1].text


def test_verdict_terminal_shows_own_verdict_over_upstream_image():
    # A verdict end module with an image upstream must show its own PASS/DEFECT,
    # not fall back to the upstream picture (which is what a bare node click does).
    img = np.full((10, 10, 3), 60, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("v", "ThresholdVerdictNode", 0.0, 0.0, {"threshold": 0.5}),
    ]
    edges = [SerializedEdge("src", "image", "v", "score")]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "v": {"verdict": PipelineValue("verdict", False)},
    }
    views = resolve_results_for_full_run(
        nodes=nodes, edges=edges, node_outputs=node_outputs
    )
    assert len(views) == 1
    assert views[0].source_node_id == "v"
    assert views[0].kind == "text" and "DEFECT" in views[0].text


def test_resolve_results_skips_terminals_without_outputs():
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("v", "ThresholdVerdictNode", 0.0, 0.0, {"threshold": 0.5}),
    ]
    edges = [SerializedEdge("src", "image", "v", "score")]
    # 'v' never ran (no entry in node_outputs) → skipped, not an error.
    node_outputs = {"src": {"image": PipelineValue("image", np.zeros((4, 4, 3), np.uint8))}}
    views = resolve_results_for_full_run(
        nodes=nodes, edges=edges, node_outputs=node_outputs
    )
    assert views == []

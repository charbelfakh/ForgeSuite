"""Tests for the generic Display Output node (accepts any kind, shows any result)."""

from __future__ import annotations

import numpy as np
import pytest

from core.pipeline.node import DisplayOutputNode
from core.pipeline.serialization import (
    SerializedEdge,
    SerializedNode,
    build_runtime_node,
    default_node_config,
)
from core.pipeline.specs import (
    PALETTE_NODE_TYPES,
    get_node_spec,
    validate_node_connection,
)
from core.pipeline.types import PipelineTypeError, PipelineValue
from ui.viewmodels.pipeline_result import (
    resolve_result_for_full_run,
    resolve_result_for_node,
)


def test_display_output_in_palette_and_specs():
    assert "DisplayOutputNode" in PALETTE_NODE_TYPES
    spec = get_node_spec("DisplayOutputNode")
    assert spec["inputs"] == {"value": "any"}
    assert spec["outputs"] == {"value": "any"}
    assert default_node_config("DisplayOutputNode") == {}


@pytest.mark.parametrize(
    "from_type, from_port",
    [
        ("SourceImageNode", "image"),
        ("ScoreOutputNode", "score"),
        ("ThresholdVerdictNode", "verdict"),
        ("CaliperDistanceNode", "measurement"),
        ("BarcodeReadNode", "text_list"),
    ],
)
def test_display_output_accepts_any_kind(from_type, from_port):
    # The wildcard 'value' port connects from every output kind without error.
    validate_node_connection(from_type, from_port, "DisplayOutputNode", "value")


def test_display_output_passes_value_through_unchanged():
    node = build_runtime_node(SerializedNode("d", "DisplayOutputNode", 0.0, 0.0, {}))
    assert isinstance(node, DisplayOutputNode)
    payload = PipelineValue("score", 0.75)
    out = node.run({"value": payload})
    assert out["value"] is payload


def test_display_output_rejects_non_pipeline_value():
    node = DisplayOutputNode("d")
    with pytest.raises(PipelineTypeError):
        node.run({"value": "not-a-value"})


def test_display_output_resolves_upstream_image_result():
    img = np.full((20, 30, 3), 90, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("disp", "DisplayOutputNode", 0.0, 0.0, {}),
    ]
    edges = [SerializedEdge("src", "image", "disp", "value")]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "disp": {"value": PipelineValue("image", img)},
    }
    view = resolve_result_for_node("disp", nodes=nodes, edges=edges, node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "image"
    assert view.image is not None and view.image.shape == img.shape
    # Result is re-attributed to the Display node, not the upstream source.
    assert view.source_node_id == "disp"
    assert "disp" in view.title and "src" not in view.title


def test_display_output_resolves_upstream_verdict_text():
    nodes = [
        SerializedNode("v", "ThresholdVerdictNode", 0.0, 0.0, {"threshold": 0.5}),
        SerializedNode("disp", "DisplayOutputNode", 0.0, 0.0, {}),
    ]
    edges = [SerializedEdge("v", "verdict", "disp", "value")]
    node_outputs = {
        "v": {"verdict": PipelineValue("verdict", True)},
        "disp": {"value": PipelineValue("verdict", True)},
    }
    view = resolve_result_for_node("disp", nodes=nodes, edges=edges, node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "text"
    assert "PASS" in view.text


def test_build_runtime_graph_accepts_any_edge():
    # Regression: the runtime graph's own kind check must honor the 'any' wildcard
    # (previously raised on text_list -> any).
    from core.pipeline.serialization import (
        PIPELINE_VERSION,
        PipelineDocument,
        build_runtime_graph,
    )

    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode("br", "BarcodeReadNode", 0.0, 0.0, {}),
            SerializedNode("disp", "DisplayOutputNode", 0.0, 0.0, {}),
        ],
        edges=[SerializedEdge("br", "text_list", "disp", "value")],
    )
    graph = build_runtime_graph(doc)
    assert "disp" in graph.nodes
    assert len(graph.edges) == 1


def test_full_run_prefers_display_output():
    img = np.full((16, 16, 3), 70, dtype=np.uint8)
    nodes = [
        SerializedNode("src", "SourceImageNode", 0.0, 0.0, {}),
        SerializedNode("disp", "DisplayOutputNode", 0.0, 0.0, {}),
    ]
    edges = [SerializedEdge("src", "image", "disp", "value")]
    node_outputs = {
        "src": {"image": PipelineValue("image", img)},
        "disp": {"value": PipelineValue("image", img)},
    }
    view = resolve_result_for_full_run(nodes=nodes, edges=edges, node_outputs=node_outputs)
    assert view is not None
    assert view.kind == "image"

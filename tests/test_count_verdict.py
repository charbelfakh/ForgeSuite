"""Tests for CountVerdictNode and the count_in_spec helper (Qt-free)."""

from __future__ import annotations

import pytest

from core import COUNT_VERDICT_MODES, count_in_spec
from core.pipeline.node import CountVerdictNode
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedNode,
    default_node_config,
    document_from_dict,
    document_to_dict,
    node_config_from_runtime,
)
from core.pipeline.specs import (
    PALETTE_NODE_TYPES,
    get_node_spec,
    validate_node_connection,
)
from core.pipeline.types import PipelineValue

# --- pure helper -----------------------------------------------------------

def test_count_in_spec_exact():
    assert count_in_spec(3, "exact", 3, 0) is True
    assert count_in_spec(2, "exact", 3, 0) is False
    assert count_in_spec(4, "exact", 3, 0) is False


def test_count_in_spec_min():
    assert count_in_spec(5, "min", 3, 0) is True
    assert count_in_spec(3, "min", 3, 0) is True
    assert count_in_spec(2, "min", 3, 0) is False


def test_count_in_spec_range_inclusive():
    assert count_in_spec(2, "range", 2, 4) is True
    assert count_in_spec(4, "range", 2, 4) is True
    assert count_in_spec(3, "range", 2, 4) is True
    assert count_in_spec(1, "range", 2, 4) is False
    assert count_in_spec(5, "range", 2, 4) is False


def test_count_in_spec_range_swaps_inverted_bounds():
    # Defensive: high < low should still behave as an inclusive band.
    assert count_in_spec(3, "range", 4, 2) is True


def test_count_in_spec_rejects_unknown_mode():
    with pytest.raises(ValueError):
        count_in_spec(1, "bogus", 1, 1)
    assert COUNT_VERDICT_MODES == ("exact", "min", "range")


# --- node behavior ---------------------------------------------------------

def test_count_verdict_node_min_pass_and_fail():
    node = CountVerdictNode("cv", expected=2, mode="min")
    out_pass = node.run({"count": PipelineValue("count", 3)})
    out_fail = node.run({"count": PipelineValue("count", 1)})
    assert out_pass["verdict"].data is True
    assert out_fail["verdict"].data is False
    assert out_pass["verdict"].kind == "verdict"


def test_count_verdict_node_exact():
    node = CountVerdictNode("cv", expected=1, mode="exact")
    assert node.run({"count": PipelineValue("count", 1)})["verdict"].data is True
    assert node.run({"count": PipelineValue("count", 2)})["verdict"].data is False


def test_count_verdict_node_range():
    node = CountVerdictNode("cv", expected=2, mode="range", max_expected=4)
    assert node.run({"count": PipelineValue("count", 3)})["verdict"].data is True
    assert node.run({"count": PipelineValue("count", 5)})["verdict"].data is False


def test_count_verdict_node_rejects_bad_mode():
    with pytest.raises(ValueError):
        CountVerdictNode("cv", mode="nope")


def test_count_verdict_node_ports():
    node = CountVerdictNode("cv")
    assert node.input_ports == {"count": "count"}
    assert node.output_ports == {"verdict": "verdict"}


# --- registry / palette / spec --------------------------------------------

def test_count_verdict_in_palette_and_specs():
    assert "CountVerdictNode" in PALETTE_NODE_TYPES
    spec = get_node_spec("CountVerdictNode")
    assert spec["inputs"] == {"count": "count"}
    assert spec["outputs"] == {"verdict": "verdict"}


def test_count_verdict_accepts_count_from_object_detect():
    # ObjectDetectNode emits a `count` port; it must connect to CountVerdict's input.
    validate_node_connection("ObjectDetectNode", "count", "CountVerdictNode", "count")


def test_count_verdict_default_config():
    cfg = default_node_config("CountVerdictNode")
    assert cfg == {"expected": 1, "mode": "min", "max_expected": 1}


# --- serialization round trip ---------------------------------------------

def test_count_verdict_serialization_round_trip():
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode(
                "cv_1",
                "CountVerdictNode",
                10.0,
                20.0,
                {"expected": 3, "mode": "range", "max_expected": 7},
            )
        ],
        edges=[],
    )
    restored = document_from_dict(document_to_dict(doc))
    node = restored.nodes[0]
    assert node.type == "CountVerdictNode"
    assert node.config["expected"] == 3
    assert node.config["mode"] == "range"
    assert node.config["max_expected"] == 7


def test_count_verdict_runtime_config_extraction():
    node = CountVerdictNode("cv", expected=4, mode="exact", max_expected=9)
    assert node_config_from_runtime(node) == {
        "expected": 4,
        "mode": "exact",
        "max_expected": 9,
    }

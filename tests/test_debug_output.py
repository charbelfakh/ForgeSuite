"""Tests for the Debug tab formatting and node debug-flag plumbing."""

from __future__ import annotations

import numpy as np

from core.caliper import DistanceMeasurementGeometry, Measurement
from core.pipeline.types import PipelineValue
from core.text_reading import TextResult
from ui.viewmodels.pipeline_result import format_node_debug_text


def test_debug_text_renders_each_port_by_kind():
    outputs = {
        "image": PipelineValue("image", np.zeros((4, 6, 3), dtype=np.uint8)),
        "score": PipelineValue("score", 0.1234567),
        "verdict": PipelineValue("verdict", True),
        "count": PipelineValue("count", 3),
    }
    text = format_node_debug_text("blur_1", "BlurNode", outputs)
    assert "=== blur_1 (BlurNode) ===" in text
    assert "image: image = ndarray shape=(4, 6, 3) dtype=uint8" in text
    assert "score: score = 0.123457" in text
    assert "verdict: verdict = PASS" in text
    assert "count: count = 3" in text


def test_debug_text_handles_empty_outputs():
    assert "(no outputs)" in format_node_debug_text("n", "ScoreOutputNode", {})


def test_debug_text_lists_text_results():
    outputs = {
        "text_list": PipelineValue(
            "text_list", [TextResult("FORGE-1", "barcode"), TextResult("X", "ocr")]
        )
    }
    text = format_node_debug_text("br", "BarcodeReadNode", outputs)
    assert "2 item(s)" in text
    assert "FORGE-1" in text


def test_debug_text_formats_measurement():
    m = Measurement(
        measure_type="distance", value=12.5, unit="mm",
        geometry=DistanceMeasurementGeometry(
            p1=(0.0, 0.0), p2=(12.5, 0.0), scan_start=(0.0, 0.0), scan_end=(1.0, 0.0)
        ),
    )
    text = format_node_debug_text("c", "CaliperDistanceNode",
                                  {"measurement": PipelineValue("measurement", m)})
    assert "12.5 mm" in text and "distance" in text


def test_debug_text_handles_none_value():
    text = format_node_debug_text("c", "CaliperMeasurementOutputNode",
                                  {"measurement": PipelineValue("measurement", None)})
    assert "= None" in text


def test_debug_flag_round_trips_through_serialization():
    from core.pipeline.serialization import (
        PIPELINE_VERSION,
        PipelineDocument,
        SerializedNode,
        document_from_dict,
        document_to_dict,
    )

    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[SerializedNode("blur_1", "BlurNode", 0.0, 0.0,
                              {"method": "gaussian", "ksize": 3, "debug": True})],
        edges=[],
    )
    restored = document_from_dict(document_to_dict(doc))
    assert restored.nodes[0].config.get("debug") is True

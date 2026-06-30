"""Tests for px→mm calibration core + pipeline nodes (Qt-free)."""

from __future__ import annotations

import numpy as np
import pytest

from core.caliper import (
    Calibration,
    DistanceMeasurementGeometry,
    Measurement,
    PositionMeasurementGeometry,
    AngleMeasurementGeometry,
    calibrate_measurement,
)
from core.pipeline.executor import execute
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import (
    CalibrateMeasurementNode,
    CalibrationConstantNode,
)
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedNode,
    default_node_config,
    document_from_dict,
    document_to_dict,
    node_config_from_runtime,
)
from core.pipeline.specs import PALETTE_NODE_TYPES, get_node_spec, validate_node_connection
from core.pipeline.types import PipelineValue


def _distance_measurement(value_px: float) -> Measurement:
    return Measurement(
        measure_type="distance",
        value=value_px,
        unit="px",
        geometry=DistanceMeasurementGeometry(
            p1=(0.0, 0.0), p2=(value_px, 0.0), scan_start=(0.0, 0.0), scan_end=(value_px, 0.0)
        ),
    )


# --- core ------------------------------------------------------------------

def test_calibration_to_mm():
    cal = Calibration(mm_per_px=0.05)
    assert cal.to_mm(100.0) == pytest.approx(5.0)


def test_calibrate_distance_measurement_to_mm():
    m = _distance_measurement(200.0)
    out = calibrate_measurement(m, Calibration(0.1))
    assert out.unit == "mm"
    assert out.value == pytest.approx(20.0)
    # Geometry (pixel coords) preserved for overlay drawing.
    assert out.geometry is m.geometry


def test_calibrate_position_measurement_to_mm():
    m = Measurement(
        measure_type="position",
        value=50.0,
        unit="px",
        geometry=PositionMeasurementGeometry(
            scan_start=(0.0, 0.0), scan_end=(100.0, 0.0), edge_point=(50.0, 0.0)
        ),
    )
    out = calibrate_measurement(m, Calibration(0.2))
    assert out.unit == "mm"
    assert out.value == pytest.approx(10.0)


def test_calibrate_angle_is_unchanged():
    m = Measurement(
        measure_type="angle",
        value=37.0,
        unit="deg",
        geometry=AngleMeasurementGeometry(
            line1_start=(0.0, 0.0), line1_end=(1.0, 0.0),
            line2_start=(0.0, 0.0), line2_end=(0.0, 1.0),
        ),
    )
    out = calibrate_measurement(m, Calibration(0.1))
    assert out.unit == "deg"
    assert out.value == pytest.approx(37.0)
    assert out is m


# --- nodes -----------------------------------------------------------------

def test_calibration_constant_node_emits_calibration():
    node = CalibrationConstantNode("cal", mm_per_px=0.25)
    out = node.run({})
    value = out["calibration"]
    assert value.kind == "calibration"
    assert isinstance(value.data, Calibration)
    assert value.data.mm_per_px == pytest.approx(0.25)


def test_calibrate_measurement_node_converts_and_emits_value():
    node = CalibrateMeasurementNode("conv")
    out = node.run(
        {
            "measurement": PipelineValue("measurement", _distance_measurement(80.0)),
            "calibration": PipelineValue("calibration", Calibration(0.5)),
        }
    )
    assert out["measurement"].data.unit == "mm"
    assert out["measurement"].data.value == pytest.approx(40.0)
    # `value` (score kind) lets a ToleranceVerdict compare in mm.
    assert out["value"].kind == "score"
    assert out["value"].data == pytest.approx(40.0)


def test_calibrate_node_ports():
    node = CalibrateMeasurementNode("conv")
    assert node.input_ports == {"measurement": "measurement", "calibration": "calibration"}
    assert node.output_ports == {"measurement": "measurement", "value": "score"}


# --- pipeline integration --------------------------------------------------

def test_calibration_flows_through_pipeline_to_mm():
    """Calibration + measurement → CalibrateMeasurement converts in a real run."""
    from core.pipeline.node import Node

    class MeasurementSourceNode(Node):
        def __init__(self) -> None:
            super().__init__("src", "src", {}, {"measurement": "measurement"})

        def run(self, inputs):
            return {"measurement": PipelineValue("measurement", _distance_measurement(300.0))}

    graph = PipelineGraph()
    graph.add_node(MeasurementSourceNode())
    graph.add_node(CalibrationConstantNode("cal", mm_per_px=0.1))
    graph.add_node(CalibrateMeasurementNode("conv"))
    graph.add_edge(Edge("src", "measurement", "conv", "measurement"))
    graph.add_edge(Edge("cal", "calibration", "conv", "calibration"))

    result = execute(graph)
    out = result.outputs["conv"]["measurement"].data
    assert out.unit == "mm"
    assert out.value == pytest.approx(30.0)


# --- specs / palette / serialization --------------------------------------

def test_calibration_nodes_in_palette_and_specs():
    assert "CalibrationConstantNode" in PALETTE_NODE_TYPES
    assert "CalibrateMeasurementNode" in PALETTE_NODE_TYPES
    assert get_node_spec("CalibrationConstantNode")["outputs"] == {"calibration": "calibration"}
    spec = get_node_spec("CalibrateMeasurementNode")
    assert spec["inputs"] == {"measurement": "measurement", "calibration": "calibration"}


def test_calibration_value_feeds_tolerance_verdict():
    # CalibrateMeasurement.value (score) → ToleranceVerdict.score lets mm be compared.
    validate_node_connection("CalibrateMeasurementNode", "value", "ToleranceVerdictNode", "score")
    # And the calibration port wires from constant into the converter.
    validate_node_connection(
        "CalibrationConstantNode", "calibration", "CalibrateMeasurementNode", "calibration"
    )


def test_calibration_default_config_and_round_trip():
    assert default_node_config("CalibrationConstantNode") == {"mm_per_px": 1.0}
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode("cal", "CalibrationConstantNode", 0.0, 0.0, {"mm_per_px": 0.042}),
            SerializedNode("conv", "CalibrateMeasurementNode", 0.0, 0.0, {}),
        ],
        edges=[],
    )
    restored = document_from_dict(document_to_dict(doc))
    cal = next(n for n in restored.nodes if n.id == "cal")
    assert cal.config["mm_per_px"] == pytest.approx(0.042)


def test_calibration_runtime_config_extraction():
    node = CalibrationConstantNode("cal", mm_per_px=0.33)
    assert node_config_from_runtime(node) == {"mm_per_px": pytest.approx(0.33)}

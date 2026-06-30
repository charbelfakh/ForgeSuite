"""Tests for caliper distance measurement and tolerance pipeline nodes."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from core import measurement_in_tolerance
from core.caliper import (
    AngleMeasurementGeometry,
    Measurement,
    PositionMeasurementGeometry,
    ScanLine,
    measure_angle,
    measure_distance,
    measure_position,
)
from core.pipeline.executor import execute
from core.pipeline.serialization import (
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
    node_config_from_runtime,
)


def _vertical_step_image(width: int = 120, height: int = 60) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, 40:80] = 255
    return img


def _three_edge_image(width: int = 140, height: int = 60) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, 20:50] = 255
    img[:, 75:110] = 255
    return img


def _angled_lines_image(
    angle_deg: float,
    *,
    size: int = 200,
    center: tuple[int, int] = (100, 100),
    length: int = 80,
) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cx, cy = center
    cv2.line(img, (cx - length, cy), (cx + length, cy), (255, 255, 255), 4)
    angle_rad = math.radians(angle_deg)
    x2 = int(round(cx + length * math.cos(angle_rad)))
    y2 = int(round(cy - length * math.sin(angle_rad)))
    cv2.line(img, (cx, cy), (x2, y2), (255, 255, 255), 4)
    return img


def _line1_scan() -> ScanLine:
    return ScanLine(start=(30.0, 100.0), end=(170.0, 100.0), band_width=11)


def _line2_scan(angle_deg: float, *, size: int = 200, center: tuple[int, int] = (100, 100), length: int = 80) -> ScanLine:
    cx, cy = center
    angle_rad = math.radians(angle_deg)
    x2 = float(cx + length * math.cos(angle_rad))
    y2 = float(cy - length * math.sin(angle_rad))
    return ScanLine(start=(float(cx), float(cy)), end=(x2, y2), band_width=11)


def test_measure_distance_detects_known_edge_spacing():
    measurement = measure_distance(
        _vertical_step_image(),
        scan_line=ScanLine(start=(10.0, 30.0), end=(110.0, 30.0), band_width=5),
        edge_select="outer",
        polarity="any",
        min_strength=5.0,
    )
    assert measurement is not None
    assert measurement.measure_type == "distance"
    assert measurement.unit == "px"
    assert measurement.value == pytest.approx(40.0, abs=1.0)
    assert measurement.geometry.scan_start == pytest.approx((10.0, 30.0))
    assert measurement.geometry.scan_end == pytest.approx((110.0, 30.0))


def test_measure_distance_edge_select_and_polarity_behaviors():
    image = _three_edge_image()
    scan = ScanLine(start=(0.0, 30.0), end=(139.0, 30.0), band_width=3)

    outer = measure_distance(
        image, scan_line=scan, edge_select="outer", polarity="any", min_strength=5.0
    )
    inner = measure_distance(
        image, scan_line=scan, edge_select="inner", polarity="any", min_strength=5.0
    )
    rising = measure_distance(
        image, scan_line=scan, edge_select="first_pair", polarity="rising", min_strength=5.0
    )
    assert outer is not None and inner is not None and rising is not None
    assert outer.value > inner.value
    assert rising.value > 0.0


def test_measure_distance_returns_none_when_not_enough_edges():
    flat = np.zeros((50, 80, 3), dtype=np.uint8)
    measurement = measure_distance(
        flat,
        scan_line=ScanLine(start=(5.0, 25.0), end=(75.0, 25.0), band_width=3),
        min_strength=10.0,
    )
    assert measurement is None


def test_measurement_in_tolerance_both_sides():
    assert measurement_in_tolerance(10.0, nominal=10.0, tolerance=0.5)
    assert measurement_in_tolerance(9.5, nominal=10.0, tolerance=0.5)
    assert measurement_in_tolerance(10.5, nominal=10.0, tolerance=0.5)
    assert not measurement_in_tolerance(9.49, nominal=10.0, tolerance=0.5)
    assert not measurement_in_tolerance(10.51, nominal=10.0, tolerance=0.5)


def test_caliper_distance_node_no_result_does_not_crash_dependents():
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "caliper",
                "CaliperDistanceNode",
                0.0,
                0.0,
                {
                    "x1": 0.1,
                    "y1": 0.5,
                    "x2": 0.9,
                    "y2": 0.5,
                    "band_width": 3,
                    "edge_select": "outer",
                    "polarity": "any",
                    "min_strength": 1000.0,
                },
            ),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 10.0, "tolerance": 1.0},
            ),
            SerializedNode("combine", "CombineNode", 0.0, 0.0, {"mode": "all_pass"}),
        ],
        edges=[
            SerializedEdge("source", "image", "caliper", "image"),
            SerializedEdge("caliper", "value", "tol", "score"),
            SerializedEdge("tol", "verdict", "combine", "verdict_a"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=np.zeros((60, 120, 3), dtype=np.uint8))
    result = execute(graph)
    assert result.outputs["caliper"]["measurement"].kind == "measurement"
    assert result.outputs["caliper"]["measurement"].data is None
    assert math.isnan(float(result.outputs["caliper"]["value"].data))
    assert result.outputs["tol"]["verdict"].kind == "verdict"
    assert result.outputs["combine"]["verdict"].kind == "verdict"


def test_caliper_serialization_roundtrip_and_measurement_output_resolution():
    from core.pipeline.node import CaliperDistanceNode, CaliperMeasurementOutputNode
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    image = _vertical_step_image()
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode("caliper", "CaliperDistanceNode", 0.0, 0.0, {}),
            SerializedNode("measure_out", "CaliperMeasurementOutputNode", 0.0, 0.0, {}),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 40.0, "tolerance": 2.0},
            ),
        ],
        edges=[
            SerializedEdge("source", "image", "caliper", "image"),
            SerializedEdge("caliper", "measurement", "measure_out", "measurement"),
            SerializedEdge("caliper", "value", "tol", "score"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=image)
    assert isinstance(graph.nodes["caliper"], CaliperDistanceNode)
    assert isinstance(graph.nodes["measure_out"], CaliperMeasurementOutputNode)
    assert default_node_config("CaliperMeasurementOutputNode") == {}
    assert node_config_from_runtime(graph.nodes["measure_out"]) == {}

    result = execute(graph)
    measurement_payload = result.outputs["measure_out"]["measurement"].data
    assert isinstance(measurement_payload, Measurement)
    assert result.outputs["tol"]["verdict"].kind == "verdict"

    view = resolve_result_for_full_run(
        nodes=doc.nodes,
        edges=doc.edges,
        node_outputs=result.outputs,
    )
    assert view is not None
    assert view.kind == "measurement_overlay"
    assert view.source_node_id == "measure_out"
    assert view.measurement is not None
    assert view.text is not None and "Distance" in view.text


def test_measure_angle_two_line_known_angle_and_geometry():
    image = _angled_lines_image(45.0)
    measurement = measure_angle(
        image,
        region1=_line1_scan(),
        region2_or_reference=_line2_scan(45.0),
        angle_convention="acute",
        min_edge_points=10,
    )
    assert measurement is not None
    assert measurement.measure_type == "angle"
    assert measurement.unit == "deg"
    assert measurement.value == pytest.approx(45.0, abs=2.0)
    assert isinstance(measurement.geometry, AngleMeasurementGeometry)
    assert measurement.geometry.line1_start != measurement.geometry.line1_end
    assert measurement.geometry.line2_start != measurement.geometry.line2_end


def test_measure_angle_reference_mode_against_horizontal():
    image = _angled_lines_image(30.0)
    measurement = measure_angle(
        image,
        region1=_line2_scan(30.0),
        region2_or_reference=0.0,
        angle_convention="acute",
        min_edge_points=10,
    )
    assert measurement is not None
    assert measurement.value == pytest.approx(30.0, abs=2.0)


def test_measure_angle_acute_vs_directed_conventions():
    region1 = ScanLine(start=(0.0, 0.0), end=(10.0, 0.0), band_width=3)
    region2 = ScanLine(start=(0.0, 0.0), end=(0.0, 10.0), band_width=3)
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    def fake_fit(_bgr: np.ndarray, scan_line: ScanLine):
        if scan_line is region1:
            return 10.0, (5.0, 5.0)
        return 110.0, (5.0, 5.0)

    acute = measure_angle(
        image,
        region1=region1,
        region2_or_reference=region2,
        angle_convention="acute",
        line_fitter=fake_fit,
    )
    directed = measure_angle(
        image,
        region1=region1,
        region2_or_reference=region2,
        angle_convention="directed",
        line_fitter=fake_fit,
    )
    assert acute is not None and directed is not None
    assert acute.value == pytest.approx(80.0, abs=0.1)
    assert directed.value == pytest.approx(100.0, abs=0.1)


def test_measure_angle_returns_none_on_failed_fit():
    flat = np.zeros((80, 80, 3), dtype=np.uint8)
    measurement = measure_angle(
        flat,
        region1=_line1_scan(),
        region2_or_reference=_line2_scan(45.0),
        min_edge_points=20,
    )
    assert measurement is None


def test_caliper_angle_node_no_result_does_not_crash_dependents():
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "angle",
                "CaliperAngleNode",
                0.0,
                0.0,
                {
                    "x1": 0.1,
                    "y1": 0.5,
                    "x2": 0.9,
                    "y2": 0.5,
                    "mode": "two_line",
                    "r2_x1": 0.2,
                    "r2_y1": 0.8,
                    "r2_x2": 0.8,
                    "r2_y2": 0.2,
                    "band_width": 7,
                    "min_edge_points": 1000,
                },
            ),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 45.0, "tolerance": 2.0},
            ),
            SerializedNode("combine", "CombineNode", 0.0, 0.0, {"mode": "all_pass"}),
        ],
        edges=[
            SerializedEdge("source", "image", "angle", "image"),
            SerializedEdge("angle", "value", "tol", "score"),
            SerializedEdge("tol", "verdict", "combine", "verdict_a"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=np.zeros((60, 120, 3), dtype=np.uint8))
    result = execute(graph)
    assert result.outputs["angle"]["measurement"].kind == "measurement"
    assert result.outputs["angle"]["measurement"].data is None
    assert math.isnan(float(result.outputs["angle"]["value"].data))
    assert result.outputs["tol"]["verdict"].kind == "verdict"
    assert result.outputs["combine"]["verdict"].kind == "verdict"


def test_caliper_angle_tolerance_verdict_and_combine():
    image = _angled_lines_image(45.0)
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "angle",
                "CaliperAngleNode",
                0.0,
                0.0,
                {
                    "x1": 0.15,
                    "y1": 0.5,
                    "x2": 0.85,
                    "y2": 0.5,
                    "mode": "two_line",
                    "r2_x1": 0.5,
                    "r2_y1": 0.5,
                    "r2_x2": 0.85,
                    "r2_y2": 0.15,
                    "band_width": 11,
                    "min_edge_points": 10,
                    "angle_convention": "acute",
                },
            ),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 45.0, "tolerance": 2.0},
            ),
            SerializedNode("combine", "CombineNode", 0.0, 0.0, {"mode": "all_pass"}),
        ],
        edges=[
            SerializedEdge("source", "image", "angle", "image"),
            SerializedEdge("angle", "value", "tol", "score"),
            SerializedEdge("tol", "verdict", "combine", "verdict_a"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=image)
    result = execute(graph)
    measurement = result.outputs["angle"]["measurement"].data
    assert isinstance(measurement, Measurement)
    assert measurement.unit == "deg"
    assert measurement.value == pytest.approx(45.0, abs=2.0)
    assert bool(result.outputs["tol"]["verdict"].data)
    assert bool(result.outputs["combine"]["verdict"].data)


def test_caliper_angle_serialization_roundtrip_and_measurement_output_resolution():
    from core.pipeline.node import CaliperAngleNode, CaliperMeasurementOutputNode
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    image = _angled_lines_image(45.0)
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "angle",
                "CaliperAngleNode",
                0.0,
                0.0,
                {
                    "x1": 0.15,
                    "y1": 0.5,
                    "x2": 0.85,
                    "y2": 0.5,
                    "mode": "two_line",
                    "r2_x1": 0.5,
                    "r2_y1": 0.5,
                    "r2_x2": 0.85,
                    "r2_y2": 0.15,
                    "band_width": 11,
                    "min_edge_points": 10,
                },
            ),
            SerializedNode("measure_out", "CaliperMeasurementOutputNode", 0.0, 0.0, {}),
        ],
        edges=[
            SerializedEdge("source", "image", "angle", "image"),
            SerializedEdge("angle", "measurement", "measure_out", "measurement"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=image)
    angle_node = graph.nodes["angle"]
    assert isinstance(angle_node, CaliperAngleNode)
    assert isinstance(graph.nodes["measure_out"], CaliperMeasurementOutputNode)
    assert default_node_config("CaliperAngleNode")["mode"] == "two_line"
    assert default_node_config("CaliperAngleNode")["angle_convention"] == "acute"
    roundtrip = node_config_from_runtime(angle_node)
    assert roundtrip["mode"] == "two_line"
    assert roundtrip["angle_convention"] == "acute"

    result = execute(graph)
    measurement_payload = result.outputs["measure_out"]["measurement"].data
    assert isinstance(measurement_payload, Measurement)
    assert measurement_payload.measure_type == "angle"

    view = resolve_result_for_full_run(
        nodes=doc.nodes,
        edges=doc.edges,
        node_outputs=result.outputs,
    )
    assert view is not None
    assert view.kind == "measurement_overlay"
    assert view.source_node_id == "measure_out"
    assert view.measurement is not None
    assert view.text is not None and "Angle" in view.text and "deg" in view.text


def test_measure_position_known_edge_along_line():
    scan = ScanLine(start=(10.0, 30.0), end=(110.0, 30.0), band_width=5)
    measurement = measure_position(
        _vertical_step_image(),
        scan_line=scan,
        edge_select="first",
        polarity="rising",
        min_strength=5.0,
    )
    assert measurement is not None
    assert measurement.measure_type == "position"
    assert measurement.unit == "px"
    assert measurement.value == pytest.approx(30.0, abs=1.0)
    assert isinstance(measurement.geometry, PositionMeasurementGeometry)
    assert measurement.geometry.scan_start == pytest.approx((10.0, 30.0))
    assert measurement.geometry.scan_end == pytest.approx((110.0, 30.0))
    assert measurement.geometry.edge_point[0] == pytest.approx(40.0, abs=1.0)
    assert measurement.geometry.edge_point[1] == pytest.approx(30.0, abs=1.0)


def test_measure_position_edge_select_on_multi_edge_profile():
    image = _three_edge_image()
    scan = ScanLine(start=(0.0, 30.0), end=(139.0, 30.0), band_width=3)

    first = measure_position(
        image, scan_line=scan, edge_select="first", polarity="any", min_strength=5.0
    )
    last = measure_position(
        image, scan_line=scan, edge_select="last", polarity="any", min_strength=5.0
    )
    strongest = measure_position(
        image, scan_line=scan, edge_select="strongest", polarity="any", min_strength=5.0
    )
    assert first is not None and last is not None and strongest is not None
    assert first.value < last.value
    assert first.value == pytest.approx(20.0, abs=2.0)
    assert last.value == pytest.approx(110.0, abs=2.0)
    assert strongest.value > 0.0


def test_measure_position_polarity_filtering():
    image = _three_edge_image()
    scan = ScanLine(start=(0.0, 30.0), end=(139.0, 30.0), band_width=3)

    rising = measure_position(
        image, scan_line=scan, edge_select="first", polarity="rising", min_strength=5.0
    )
    falling = measure_position(
        image, scan_line=scan, edge_select="first", polarity="falling", min_strength=5.0
    )
    assert rising is not None and falling is not None
    assert rising.value != falling.value


def test_measure_position_returns_none_when_no_qualifying_edge():
    flat = np.zeros((50, 80, 3), dtype=np.uint8)
    measurement = measure_position(
        flat,
        scan_line=ScanLine(start=(5.0, 25.0), end=(75.0, 25.0), band_width=3),
        min_strength=10.0,
    )
    assert measurement is None


def test_caliper_position_node_no_result_does_not_crash_dependents():
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "position",
                "CaliperPositionNode",
                0.0,
                0.0,
                {
                    "x1": 0.1,
                    "y1": 0.5,
                    "x2": 0.9,
                    "y2": 0.5,
                    "band_width": 3,
                    "edge_select": "first",
                    "polarity": "any",
                    "min_strength": 1000.0,
                },
            ),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 30.0, "tolerance": 2.0},
            ),
            SerializedNode("combine", "CombineNode", 0.0, 0.0, {"mode": "all_pass"}),
        ],
        edges=[
            SerializedEdge("source", "image", "position", "image"),
            SerializedEdge("position", "value", "tol", "score"),
            SerializedEdge("tol", "verdict", "combine", "verdict_a"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=np.zeros((60, 120, 3), dtype=np.uint8))
    result = execute(graph)
    assert result.outputs["position"]["measurement"].kind == "measurement"
    assert result.outputs["position"]["measurement"].data is None
    assert math.isnan(float(result.outputs["position"]["value"].data))
    assert result.outputs["tol"]["verdict"].kind == "verdict"
    assert result.outputs["combine"]["verdict"].kind == "verdict"


def test_caliper_position_tolerance_verdict_and_combine():
    image = _vertical_step_image()
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "position",
                "CaliperPositionNode",
                0.0,
                0.0,
                {
                    "x1": 0.083,
                    "y1": 0.5,
                    "x2": 0.917,
                    "y2": 0.5,
                    "band_width": 5,
                    "edge_select": "first",
                    "polarity": "rising",
                    "min_strength": 5.0,
                },
            ),
            SerializedNode(
                "tol",
                "ToleranceVerdictNode",
                0.0,
                0.0,
                {"nominal": 30.0, "tolerance": 2.0},
            ),
            SerializedNode("combine", "CombineNode", 0.0, 0.0, {"mode": "all_pass"}),
        ],
        edges=[
            SerializedEdge("source", "image", "position", "image"),
            SerializedEdge("position", "value", "tol", "score"),
            SerializedEdge("tol", "verdict", "combine", "verdict_a"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=image)
    result = execute(graph)
    measurement = result.outputs["position"]["measurement"].data
    assert isinstance(measurement, Measurement)
    assert measurement.measure_type == "position"
    assert measurement.unit == "px"
    assert measurement.value == pytest.approx(30.0, abs=2.0)
    assert bool(result.outputs["tol"]["verdict"].data)
    assert bool(result.outputs["combine"]["verdict"].data)


def test_caliper_position_serialization_roundtrip_and_measurement_output_resolution():
    from core.pipeline.node import CaliperMeasurementOutputNode, CaliperPositionNode
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    image = _vertical_step_image()
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "position",
                "CaliperPositionNode",
                0.0,
                0.0,
                {
                    "edge_select": "first",
                    "polarity": "rising",
                    "min_strength": 5.0,
                },
            ),
            SerializedNode("measure_out", "CaliperMeasurementOutputNode", 0.0, 0.0, {}),
        ],
        edges=[
            SerializedEdge("source", "image", "position", "image"),
            SerializedEdge("position", "measurement", "measure_out", "measurement"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=image)
    position_node = graph.nodes["position"]
    assert isinstance(position_node, CaliperPositionNode)
    assert isinstance(graph.nodes["measure_out"], CaliperMeasurementOutputNode)
    assert default_node_config("CaliperPositionNode")["edge_select"] == "first"
    roundtrip = node_config_from_runtime(position_node)
    assert roundtrip["edge_select"] == "first"

    result = execute(graph)
    measurement_payload = result.outputs["measure_out"]["measurement"].data
    assert isinstance(measurement_payload, Measurement)
    assert measurement_payload.measure_type == "position"

    view = resolve_result_for_full_run(
        nodes=doc.nodes,
        edges=doc.edges,
        node_outputs=result.outputs,
    )
    assert view is not None
    assert view.kind == "measurement_overlay"
    assert view.source_node_id == "measure_out"
    assert view.measurement is not None
    assert view.text is not None and "Position" in view.text and "px" in view.text

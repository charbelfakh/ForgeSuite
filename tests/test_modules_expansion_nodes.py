"""Integration tests for the expansion nodes: preprocessing, color, geometry,
math, and fixture — node behavior + specs/palette/serialization wiring."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.pipeline.node import (
    BlurNode,
    CircleFitNode,
    ColorPresenceNode,
    ContrastNode,
    FixtureNode,
    MathNode,
    MorphologyNode,
    ThresholdImageNode,
)
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedNode,
    build_runtime_graph,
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
from core.template_matching import Pose

_IMAGE_NODES = ["BlurNode", "MorphologyNode", "ThresholdImageNode", "ContrastNode", "ColorThresholdNode"]
_ALL_NEW = _IMAGE_NODES + ["ColorPresenceNode", "CircleFitNode", "MathNode", "FixtureNode"]


def _img():
    img = np.full((120, 120, 3), 60, dtype=np.uint8)
    cv2.circle(img, (60, 60), 28, (255, 255, 255), -1)
    return img


# --- palette / specs -------------------------------------------------------

def test_all_expansion_nodes_in_palette_and_specs():
    for nt in _ALL_NEW:
        assert nt in PALETTE_NODE_TYPES, nt
        get_node_spec(nt)


def test_image_nodes_preserve_image_kind():
    for nt in _IMAGE_NODES:
        spec = get_node_spec(nt)
        assert spec["inputs"].get("image") == "image"
        assert spec["outputs"].get("image") == "image"


# --- node behavior ---------------------------------------------------------

def test_preprocessing_nodes_run():
    img = _img()
    assert BlurNode("b").run({"image": PipelineValue("image", img)})["image"].data.shape == img.shape
    assert MorphologyNode("m").run({"image": PipelineValue("image", img)})["image"].data.shape == img.shape
    assert ThresholdImageNode("t", method="otsu").run({"image": PipelineValue("image", img)})["image"].data.shape == img.shape
    assert ContrastNode("c", mode="clahe").run({"image": PipelineValue("image", img)})["image"].data.shape == img.shape


def test_color_presence_outputs_score_and_image():
    img = _img()
    out = ColorPresenceNode("cp", v_low=200).run({"image": PipelineValue("image", img)})
    assert 0.0 <= out["score"].data <= 1.0
    assert out["image"].data.shape == img.shape


def test_math_node_ops():
    a, b = PipelineValue("score", 6.0), PipelineValue("score", 3.0)
    assert MathNode("m", op="add").run({"a": a, "b": b})["score"].data == 9.0
    assert MathNode("m", op="divide").run({"a": a, "b": b})["score"].data == 2.0
    # Divide by zero → NaN, no crash.
    z = MathNode("m", op="divide").run({"a": a, "b": PipelineValue("score", 0.0)})["score"].data
    assert z != z  # NaN
    with pytest.raises(ValueError):
        MathNode("m", op="pow")


def test_circle_fit_node_measurement():
    out = CircleFitNode("cf").run({"image": PipelineValue("image", _img())})
    assert out["measurement"].data is not None
    assert out["measurement"].data.measure_type == "diameter"
    assert out["value"].data > 0


def test_fixture_node_emits_transform():
    from core.fixture import FixtureTransform

    out = FixtureNode("fx", ref_x=0.5, ref_y=0.5, ref_angle_deg=0.0).run({
        "pose": PipelineValue("pose", Pose((0.3, 0.7), 20.0, 1.0)),
    })
    transform = out["fixture"].data
    assert isinstance(transform, FixtureTransform)
    assert (transform.live_cx, transform.live_cy) == (0.3, 0.7)
    assert transform.angle_delta_deg == 20.0


def test_fixture_node_rejects_non_pose():
    with pytest.raises(Exception):
        FixtureNode("fx").run({
            "pose": PipelineValue("pose", "not a pose"),
        })


def test_roi_node_without_fixture_is_unchanged():
    from core.pipeline.node import RoiRectangleNode

    node = RoiRectangleNode("roi", {"roi_type": "rectangle", "center_x": 0.5,
                                    "center_y": 0.5, "width": 0.2, "height": 0.2})
    out = node.run({"image": PipelineValue("image", _img())})
    assert out["roi"].data["center_x"] == pytest.approx(0.5)
    assert out["roi"].data["center_y"] == pytest.approx(0.5)


def test_roi_node_applies_wired_fixture():
    from core.fixture import FixtureReference, fixture_transform
    from core.pipeline.node import RoiRectangleNode

    node = RoiRectangleNode("roi", {"roi_type": "rectangle", "center_x": 0.5,
                                    "center_y": 0.5, "width": 0.2, "height": 0.2})
    # Part located at (0.7, 0.3); reference centred. ROI should shift to follow it.
    transform = fixture_transform(
        Pose((0.7, 0.3), 0.0, 1.0), FixtureReference(0.5, 0.5, 0.0)
    )
    out = node.run({
        "image": PipelineValue("image", _img()),
        "fixture": PipelineValue("fixture", transform),
    })
    assert out["roi"].data["center_x"] == pytest.approx(0.7)
    assert out["roi"].data["center_y"] == pytest.approx(0.3)
    # The node's stored base config is untouched.
    assert node.roi_config["center_x"] == pytest.approx(0.5)


# --- connections -----------------------------------------------------------

def test_expansion_connections_validate():
    # Preprocessing chains image→image into any image consumer.
    validate_node_connection("BlurNode", "image", "ThresholdImageNode", "image")
    validate_node_connection("ContrastNode", "image", "BlobDetectNode", "image")
    # Color presence score feeds a threshold verdict.
    validate_node_connection("ColorPresenceNode", "score", "ThresholdVerdictNode", "score")
    # Circle fit value feeds tolerance; measurement feeds the measurement output.
    validate_node_connection("CircleFitNode", "value", "ToleranceVerdictNode", "score")
    validate_node_connection("CircleFitNode", "measurement", "CaliperMeasurementOutputNode", "measurement")
    # Template-match pose drives the fixture.
    validate_node_connection("TemplateMatchNode", "pose", "FixtureNode", "pose")
    # Math combines two scores.
    validate_node_connection("ScoreOutputNode", "score", "MathNode", "a")


# --- serialization round-trip ---------------------------------------------

@pytest.mark.parametrize("node_type", _ALL_NEW)
def test_default_config_is_dict(node_type):
    assert isinstance(default_node_config(node_type), dict)


def test_round_trip_preserves_configs():
    configs = {
        "BlurNode": {"method": "median", "ksize": 7},
        "MorphologyNode": {"op": "close", "ksize": 5, "iterations": 2},
        "ThresholdImageNode": {"method": "adaptive", "thresh": 90.0, "maxval": 255.0, "block_size": 15, "c": 3.0},
        "ContrastNode": {"mode": "gamma", "alpha": 1.2, "beta": 5.0, "gamma": 0.7, "clip_limit": 3.0, "tile": 8},
        "ColorThresholdNode": {"h_low": 5, "s_low": 50, "v_low": 50, "h_high": 20, "s_high": 255, "v_high": 255},
        "ColorPresenceNode": {"h_low": 0, "s_low": 0, "v_low": 0, "h_high": 30, "s_high": 200, "v_high": 200},
        "CircleFitNode": {"dp": 1.5, "min_dist_frac": 0.3, "param1": 120.0, "param2": 25.0, "min_radius_frac": 0.1, "max_radius_frac": 0.4},
        "MathNode": {"op": "multiply"},
        "FixtureNode": {"ref_x": 0.4, "ref_y": 0.6, "ref_angle_deg": 12.0, "correct_rotation": False},
    }
    nodes = [SerializedNode(nt.lower(), nt, 0.0, 0.0, cfg) for nt, cfg in configs.items()]
    doc = PipelineDocument(version=PIPELINE_VERSION, nodes=nodes, edges=[])
    restored = document_from_dict(document_to_dict(doc))
    by_id = {n.id: n for n in restored.nodes}
    for nt, cfg in configs.items():
        for key, val in cfg.items():
            assert by_id[nt.lower()].config[key] == val, f"{nt}.{key}"


def test_runtime_config_extraction_round_trips():
    # Build runtime nodes from a doc, then extract config back.
    cfg = {"method": "median", "ksize": 9}
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[SerializedNode("b", "BlurNode", 0.0, 0.0, cfg)],
        edges=[],
    )
    graph = build_runtime_graph(doc)
    runtime_node = graph.nodes["b"]
    assert node_config_from_runtime(runtime_node) == cfg

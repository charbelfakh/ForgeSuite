"""Tests for template matching core, nodes, tool, and module registry."""

from __future__ import annotations

import json
import tempfile
import unittest.mock as mock
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.models.modules import (
    DEFAULT_MODULE,
    forgevision_method,
    is_trainable,
    list_module_ids,
    list_trainable_module_ids,
    methods_for_module,
    module_label,
)
from core.pipeline.executor import execute
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import SourceImageNode, TemplateMatchNode
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
    document_from_dict,
    document_to_dict,
)
from core.pipeline.specs import validate_node_connection
from core.pipeline.types import PipelineValue
from core.template_matching import (
    OrbDetectorParams,
    default_orb_params,
    encode_image_b64,
    match,
    orb_params_from_config,
    prepare_template,
    resolve_template_bgr,
)
from core.tools.base import ToolLoadContext
from core.tools.registry import TEMPLATE_MATCHING_TOOL, get_tool
from core.tools.template_matching_tool import TemplateMatchingTool
from _helpers import orb_params_for_fixtures, place_template, prepare_test_artifact, textured_template


def _template_config(template: np.ndarray, **overrides) -> dict:
    config = {
        "template_path": "",
        "template_image_b64": encode_image_b64(template),
        "detector": "orb",
        "ratio_threshold": 0.75,
        "min_inliers": 4,
        "max_matches": 5,
        **{
            "orb_fast_threshold": orb_params_for_fixtures().fast_threshold,
            "orb_edge_threshold": orb_params_for_fixtures().edge_threshold,
        },
    }
    config.update(overrides)
    return config


def test_production_orb_defaults_use_opencv_thresholds():
    params = default_orb_params()
    assert params.fast_threshold == 20
    assert params.edge_threshold == 31
    assert params.nfeatures == 2000
    node_defaults = default_node_config("TemplateMatchNode")
    assert node_defaults["orb_fast_threshold"] == 20
    assert node_defaults["orb_edge_threshold"] == 31
    assert orb_params_from_config({}).fast_threshold == 20


def test_match_finds_template_at_known_offset():
    template = textured_template()
    artifact = prepare_test_artifact(template)
    scene = np.zeros((400, 400, 3), dtype=np.uint8)
    offset_x, offset_y = 120, 80
    scene = place_template(scene, template, offset_x, offset_y)

    matches = match(scene, artifact, min_inliers=4, max_matches=3)
    assert len(matches) == 1
    match_item = matches[0]
    assert match_item.inlier_count >= 4

    expected_cx = (offset_x + template.shape[1] / 2) / 400
    expected_cy = (offset_y + template.shape[0] / 2) / 400
    assert abs(match_item.centroid_norm[0] - expected_cx) < 0.08
    assert abs(match_item.centroid_norm[1] - expected_cy) < 0.08
    assert 0.0 <= match_item.bbox_norm[0] <= 1.0
    assert match_item.bbox_norm[2] > 0.05


def test_match_handles_rotation_and_scale():
    template = textured_template()
    artifact = prepare_test_artifact(template)
    scene = np.zeros((500, 500, 3), dtype=np.uint8)
    scene = place_template(scene, template, 150, 100, angle_deg=25.0, scale=0.85)

    matches = match(scene, artifact, min_inliers=4, max_matches=3)
    assert len(matches) >= 1
    assert matches[0].inlier_count >= 4
    assert 0.7 < matches[0].scale < 1.0
    assert abs(matches[0].angle_deg) > 5.0


def test_match_returns_empty_for_no_match_scene():
    template = textured_template()
    artifact = prepare_test_artifact(template)
    scene = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(scene, (20, 20), (120, 120), (30, 30, 30), -1)

    matches = match(scene, artifact, min_inliers=8, max_matches=3)
    assert matches == []


def test_match_repeated_flat_textured_instances_degrades_gracefully():
    """Identical repeats defeat the ratio pre-filter, so the matcher must degrade safely.

    With three identical textured copies, every template keypoint has near-equally-close
    candidates at each instance; the Lowe ratio test discards those ambiguous pairs. The
    documented behavior is *graceful degradation*: at least one solid, non-duplicated
    match, never more than the number of instances, never a crash. (This is why the shipped
    scope targets distinguishable flat textured parts, not dense identical tilings.)
    """
    template = textured_template()
    artifact = prepare_test_artifact(template)
    scene = np.zeros((500, 500, 3), dtype=np.uint8)
    placements = [(60, 60), (300, 80), (160, 320)]
    for x, y in placements:
        scene = place_template(scene, template, x, y)

    matches = match(scene, artifact, min_inliers=4, max_matches=5)
    assert 1 <= len(matches) <= len(placements)
    assert matches[0].inlier_count >= 4
    # No two reported matches collapse onto the same location.
    centroids = [m.centroid_norm for m in matches]
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            dx = centroids[i][0] - centroids[j][0]
            dy = centroids[i][1] - centroids[j][1]
            assert (dx * dx + dy * dy) ** 0.5 > 0.1


def test_match_rejects_low_texture_target():
    """Backs the 'flat textured parts only' scope: a flat untextured blob yields no match."""
    # A solid, near-featureless gray square — the low-texture case we explicitly do NOT claim.
    blank = np.full((80, 80, 3), 128, dtype=np.uint8)
    artifact = prepare_test_artifact(blank)
    scene = np.full((400, 400, 3), 128, dtype=np.uint8)
    cv2.rectangle(scene, (150, 150), (230, 230), (128, 128, 128), -1)

    matches = match(scene, artifact, min_inliers=4, max_matches=3)
    assert matches == []


def test_template_match_node_outputs_match_list_count_and_pose():
    template = textured_template()
    artifact = prepare_test_artifact(template)
    scene = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 90, 70)
    node = TemplateMatchNode("tmpl", artifact=artifact, min_inliers=4)

    outputs = node.run({"image": PipelineValue("image", scene)})
    assert outputs["count"].data == 1
    assert len(outputs["match_list"].data) == 1
    assert outputs["pose"].data is not None
    assert outputs["pose"].data.centroid_norm[0] > 0.0


def test_template_match_node_accepts_cropped_image():
    template = textured_template()
    artifact = prepare_test_artifact(template)
    roi = place_template(np.zeros((200, 200, 3), dtype=np.uint8), template, 40, 30)
    node = TemplateMatchNode("tmpl", artifact=artifact, min_inliers=4)

    outputs = node.run({"image": PipelineValue("image", roi)})
    assert outputs["count"].data == 1


def test_template_port_kinds_validate():
    validate_node_connection("SourceImageNode", "image", "TemplateMatchNode", "image")
    validate_node_connection("CropNode", "image", "TemplateMatchNode", "image")
    with pytest.raises(Exception):
        validate_node_connection("SourceImageNode", "image", "BlobFilterNode", "blob_list")


def test_template_module_registry():
    assert "template_matching" in list_module_ids()
    assert module_label("template_matching") == "Template Matching"
    assert methods_for_module("template_matching") == ["default"]
    assert is_trainable("template_matching") is False
    assert "template_matching" not in list_trainable_module_ids()
    assert "blob_analysis" not in list_trainable_module_ids()
    assert DEFAULT_MODULE in list_trainable_module_ids()


def test_forgevision_method_rejects_template_matching_module():
    with pytest.raises(ValueError, match="trainable=False"):
        forgevision_method("template_matching", "default")


def test_template_matching_tool_load_and_infer():
    template = textured_template()
    tool = TemplateMatchingTool()
    loaded = tool.load(ToolLoadContext.from_config(_template_config(template)))
    scene = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 110, 90)
    score, mask = loaded.infer(scene)
    assert score == 1.0
    assert mask.shape == (400, 400)
    assert float(mask.max()) == 1.0


def test_prepare_template_called_once_per_load_not_per_infer():
    template = textured_template()
    config = _template_config(template)
    with mock.patch(
        "core.tools.template_matching_tool.prepare_template",
        wraps=prepare_template,
    ) as prepare_spy:
        loaded = TemplateMatchingTool().load(ToolLoadContext.from_config(config))
        assert prepare_spy.call_count == 1
        scene_a = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 100, 80)
        scene_b = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 140, 120)
        assert loaded.infer(scene_a)[0] == 1.0
        assert loaded.infer(scene_b)[0] == 1.0
        assert prepare_spy.call_count == 1


def test_registry_exposes_template_matching_tool():
    tool = get_tool(TEMPLATE_MATCHING_TOOL)
    assert tool.name == "TemplateMatching"
    assert tool.list_presets() == []


def test_serialization_round_trip_without_source_file():
    template = textured_template()
    scene = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 95, 85)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "template.png"
        cv2.imwrite(str(path), template)
        config = {
            "template_path": str(path),
            "template_image_b64": "",
            "detector": "orb",
            "ratio_threshold": 0.75,
            "min_inliers": 4,
            "max_matches": 5,
            "orb_fast_threshold": orb_params_for_fixtures().fast_threshold,
            "orb_edge_threshold": orb_params_for_fixtures().edge_threshold,
        }
        doc = PipelineDocument(
            version=PIPELINE_VERSION,
            nodes=[
                SerializedNode(id="source", type="SourceImageNode", x=0, y=0, config={}),
                SerializedNode(
                    id="match",
                    type="TemplateMatchNode",
                    x=0,
                    y=0,
                    config=config,
                ),
            ],
            edges=[SerializedEdge("source", "image", "match", "image")],
        )
        payload = document_to_dict(doc)
        reloaded = document_from_dict(payload)
        path.unlink()
        assert not path.exists()

        match_node = next(node for node in reloaded.nodes if node.type == "TemplateMatchNode")
        assert match_node.config.get("template_image_b64")
        assert resolve_template_bgr(match_node.config).shape == template.shape

        graph = build_runtime_graph(reloaded, source_image=scene)
        result = execute(graph)
        assert result.outputs["match"]["count"].data == 1
        assert len(result.outputs["match"]["match_list"].data) == 1


def test_pipeline_json_round_trip_reproduces_matches():
    template = textured_template()
    scene = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 100, 75)
    config = _template_config(template)

    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode(id="source", type="SourceImageNode", x=0, y=0, config={}),
            SerializedNode(
                id="match",
                type="TemplateMatchNode",
                x=0,
                y=0,
                config=config,
            ),
        ],
        edges=[SerializedEdge("source", "image", "match", "image")],
    )
    payload = document_to_dict(doc)
    json.dumps(payload)

    graph_before = build_runtime_graph(doc, source_image=scene)
    before = execute(graph_before).outputs["match"]["count"].data

    graph_after = build_runtime_graph(document_from_dict(payload), source_image=scene)
    after = execute(graph_after).outputs["match"]["count"].data

    assert before == 1
    assert after == 1


def test_template_match_node_defaults():
    defaults = default_node_config("TemplateMatchNode")
    assert defaults["detector"] == "orb"
    assert defaults["min_inliers"] == 4
    assert defaults["max_matches"] == 10
    assert defaults["orb_fast_threshold"] == 20
    assert defaults["orb_edge_threshold"] == 31
    assert defaults["orb_nfeatures"] == 2000


def test_template_nodes_execute_in_pipeline():
    template = textured_template()
    scene = place_template(np.zeros((400, 400, 3), dtype=np.uint8), template, 105, 88)
    artifact = prepare_test_artifact(template)

    graph = PipelineGraph()
    graph.add_node(SourceImageNode("source", scene))
    graph.add_node(TemplateMatchNode("match", artifact=artifact, min_inliers=4))
    graph.add_edge(Edge("source", "image", "match", "image"))

    result = execute(graph)
    assert result.outputs["match"]["count"].data == 1

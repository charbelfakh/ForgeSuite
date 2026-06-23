"""Tests for blob analysis core, nodes, tool, and module registry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.blob_analysis import BlobInfo, detect_blobs, filter_blobs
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
from core.pipeline.node import BlobDetectNode, BlobFilterNode, SourceImageNode
from core.pipeline.serialization import (
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
)
from core.pipeline.specs import validate_node_connection
from core.pipeline.types import PipelineValue
from core.tools.blob_analysis_tool import BlobAnalysisTool
from core.tools.base import ToolLoadContext
from core.tools.registry import BLOB_ANALYSIS_TOOL, get_tool


def _synthetic_two_rects(size: int = 100) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (30, 30), (255, 255, 255), thickness=-1)
    cv2.rectangle(img, (60, 60), (80, 80), (255, 255, 255), thickness=-1)
    return img


def test_detect_blobs_finds_two_white_rects_on_black():
    blobs = detect_blobs(
        _synthetic_two_rects(),
        threshold_mode="binary",
        threshold_value=127.0,
        connectivity=8,
        min_area=10,
    )
    assert len(blobs) == 2
    areas = sorted(blob.area_px for blob in blobs)
    assert areas[0] == 21 * 21
    assert areas[1] == 21 * 21
    for blob in blobs:
        assert 0.0 <= blob.bbox_norm[0] <= 1.0
        assert 0.0 <= blob.centroid_norm[0] <= 1.0
        assert 0.0 <= blob.circularity <= 1.0


def test_blob_detect_node_accepts_image_or_roi_image():
    img = _synthetic_two_rects()
    detect = BlobDetectNode("detect")

    from_image = detect.run({"image": PipelineValue("image", img)})
    assert from_image["count"].data == 2
    assert len(from_image["blob_list"].data) == 2

    from_roi = detect.run({"roi_image": PipelineValue("roi_image", img)})
    assert from_roi["count"].data == 2


def test_blob_detect_node_rejects_both_inputs():
    img = _synthetic_two_rects()
    detect = BlobDetectNode("detect")
    with pytest.raises(Exception, match="only one"):
        detect.run(
            {
                "image": PipelineValue("image", img),
                "roi_image": PipelineValue("roi_image", img),
            }
        )


def test_blob_filter_node_drops_by_area_and_circularity():
    blobs = detect_blobs(_synthetic_two_rects(), threshold_value=127.0, min_area=10)
    assert len(blobs) == 2

    large_only = filter_blobs(blobs, min_area=500, max_area=10_000)
    assert len(large_only) == 0

    small_only = filter_blobs(blobs, min_area=400, max_area=500)
    assert len(small_only) == 2

    round_only = filter_blobs(blobs, min_circularity=0.95)
    assert len(round_only) == 0


def test_blob_filter_node_runtime():
    blobs = detect_blobs(_synthetic_two_rects(), threshold_value=127.0, min_area=10)
    filt = BlobFilterNode("filter", min_area=400, max_area=500, min_circularity=0.0)
    outputs = filt.run({"blob_list": PipelineValue("blob_list", blobs)})
    assert outputs["count"].data == 2
    assert len(outputs["blob_list"].data) == 2

    strict = BlobFilterNode("strict", min_circularity=0.95)
    strict_out = strict.run({"blob_list": PipelineValue("blob_list", blobs)})
    assert strict_out["count"].data == 0


def test_blob_filter_rejects_non_blobinfo_items():
    filt = BlobFilterNode("filter")
    with pytest.raises(TypeError, match="filter"):
        filt.run({"blob_list": PipelineValue("blob_list", ["not a blob"])})


def test_blob_filter_accepts_blobinfo_list_unchanged():
    blobs = detect_blobs(_synthetic_two_rects(), threshold_value=127.0, min_area=10)
    filt = BlobFilterNode("filter", min_area=400, max_area=500)
    outputs = filt.run({"blob_list": PipelineValue("blob_list", blobs)})
    assert outputs["count"].data == 2
    assert outputs["blob_list"].data == blobs


def test_blob_overlay_output_node_passthrough():
    from core.pipeline.node import BlobOverlayOutputNode

    blobs = detect_blobs(_synthetic_two_rects(), threshold_value=127.0, min_area=10)
    node = BlobOverlayOutputNode("blob_out")
    outputs = node.run({"blob_list": PipelineValue("blob_list", blobs)})
    assert outputs["blob_list"].kind == "blob_list"
    assert outputs["blob_list"].data == blobs


def test_blob_overlay_output_serialization_roundtrip():
    from core.pipeline.node import BlobOverlayOutputNode
    from core.pipeline.serialization import node_config_from_runtime

    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("blob_out", "BlobOverlayOutputNode", 10.0, 20.0, {}),
        ],
        edges=[],
    )
    graph = build_runtime_graph(doc, source_image=_synthetic_two_rects())
    runtime = graph.nodes["blob_out"]
    assert isinstance(runtime, BlobOverlayOutputNode)
    assert default_node_config("BlobOverlayOutputNode") == {}
    assert node_config_from_runtime(runtime) == {}


def test_blob_overlay_output_resolves_result_view():
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    img = _synthetic_two_rects()
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "detect",
                "BlobDetectNode",
                0.0,
                0.0,
                {"threshold_value": 127.0, "min_area": 10, "max_area": 500},
            ),
            SerializedNode("blob_out", "BlobOverlayOutputNode", 0.0, 0.0, {}),
        ],
        edges=[
            SerializedEdge("source", "image", "detect", "image"),
            SerializedEdge("detect", "blob_list", "blob_out", "blob_list"),
        ],
    )
    graph = build_runtime_graph(doc, source_image=img)
    result = execute(graph)
    view = resolve_result_for_full_run(
        nodes=doc.nodes,
        edges=doc.edges,
        node_outputs=result.outputs,
    )
    assert view is not None
    assert view.kind == "blob_overlay"
    assert view.source_node_id == "blob_out"
    assert view.blob_count == 2


def test_blob_overlay_auto_resolve_without_explicit_output_node():
    from ui.viewmodels.pipeline_result import resolve_result_for_full_run

    img = _synthetic_two_rects()
    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode("source", "SourceImageNode", 0.0, 0.0, {}),
            SerializedNode(
                "detect",
                "BlobDetectNode",
                0.0,
                0.0,
                {"threshold_value": 127.0, "min_area": 10, "max_area": 500},
            ),
        ],
        edges=[SerializedEdge("source", "image", "detect", "image")],
    )
    graph = build_runtime_graph(doc, source_image=img)
    result = execute(graph)
    view = resolve_result_for_full_run(
        nodes=doc.nodes,
        edges=doc.edges,
        node_outputs=result.outputs,
    )
    assert view is not None
    assert view.kind == "blob_overlay"
    assert view.source_node_id == "detect"
    assert view.blob_count == 2


def test_blob_port_kinds_validate():
    validate_node_connection(
        "BlobDetectNode", "blob_list", "BlobFilterNode", "blob_list"
    )
    validate_node_connection("SourceImageNode", "image", "BlobDetectNode", "image")
    validate_node_connection("CropRoiNode", "roi_image", "BlobDetectNode", "roi_image")
    validate_node_connection(
        "BlobDetectNode", "blob_list", "BlobOverlayOutputNode", "blob_list"
    )


def test_blob_module_registry():
    assert "blob_analysis" in list_module_ids()
    assert module_label("blob_analysis") == "Blob Analysis"
    assert methods_for_module("blob_analysis") == ["default"]
    assert is_trainable("blob_analysis") is False
    assert is_trainable(DEFAULT_MODULE) is True
    assert "blob_analysis" not in list_trainable_module_ids()
    assert DEFAULT_MODULE in list_trainable_module_ids()


def test_forgevision_method_rejects_non_trainable_module():
    with pytest.raises(ValueError, match="trainable=False"):
        forgevision_method("blob_analysis", "default")


def test_blob_analysis_tool_loads_without_preset():
    tool = get_tool(BLOB_ANALYSIS_TOOL)
    assert tool.name == "BlobAnalysis"
    assert tool.list_presets() == []

    loaded = tool.load(ToolLoadContext.empty())
    score, mask = loaded.infer(_synthetic_two_rects())
    assert score == 2.0
    assert mask.shape == (100, 100)
    assert loaded.detect(_synthetic_two_rects())[0].area_px == 21 * 21


def test_blob_analysis_tool_direct_adapter():
    loaded = BlobAnalysisTool().load(ToolLoadContext.empty())
    assert loaded.infer(_synthetic_two_rects())[0] == 2.0


def test_blob_nodes_execute_in_pipeline():
    img = _synthetic_two_rects()
    graph = PipelineGraph()
    graph.add_node(SourceImageNode("source", img))
    graph.add_node(
        BlobDetectNode("detect", threshold_value=127.0, min_area=10, max_area=500)
    )
    graph.add_node(BlobFilterNode("filter", min_area=400, max_area=500))
    graph.add_edge(Edge("source", "image", "detect", "image"))
    graph.add_edge(Edge("detect", "blob_list", "filter", "blob_list"))

    result = execute(graph)
    assert "filter" in result.outputs
    assert result.outputs["filter"]["count"].data == 2


def test_blob_node_defaults_and_runtime_build():
    assert default_node_config("BlobDetectNode")["threshold_mode"] == "binary"
    assert default_node_config("BlobFilterNode")["min_circularity"] == 0.0

    doc = PipelineDocument(
        version=1,
        nodes=[
            SerializedNode(id="source", type="SourceImageNode", x=0, y=0, config={}),
            SerializedNode(
                id="detect",
                type="BlobDetectNode",
                x=0,
                y=0,
                config={"threshold_value": 127.0, "min_area": 10, "max_area": 500},
            ),
        ],
        edges=[SerializedEdge("source", "image", "detect", "image")],
    )
    graph = build_runtime_graph(doc, source_image=_synthetic_two_rects())
    result = execute(graph)
    assert result.outputs["detect"]["count"].data == 2

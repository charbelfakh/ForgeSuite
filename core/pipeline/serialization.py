"""UI-agnostic pipeline document serialization and runtime graph building."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from core import NormRect
from core.pipeline.graph import Edge, PipelineGraph, PipelineGraphError
from core.pipeline.node import (
    BlobDetectNode,
    BlobFilterNode,
    BlobOverlayOutputNode,
    CaliperAngleNode,
    CaliperDistanceNode,
    CaliperPositionNode,
    CaliperMeasurementOutputNode,
    CombineNode,
    ConstantThresholdNode,
    CropRoiNode,
    HeatmapOutputNode,
    Node,
    ObjectDetectNode,
    PoseOutputNode,
    ScoreOutputNode,
    SourceImageNode,
    TemplateMatchNode,
    ToleranceVerdictNode,
    ThresholdVerdictNode,
    ToolInferenceNode,
)
from core.pipeline.specs import NODE_SPECS, get_node_spec
from core.template_matching import (
    embed_template_in_config,
    normalize_template_match_config,
    orb_params_from_config,
    orb_params_to_config,
)
from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.registry import OBJECT_DETECTION_TOOL, TEMPLATE_MATCHING_TOOL, load_tool
from core.tools.object_detection_tool import ObjectDetectionLoadedTool
from core.tools.template_matching_tool import TemplateMatchingLoadedTool

PIPELINE_VERSION = 1


@dataclass
class SerializedNode:
    id: str
    type: str
    x: float
    y: float
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class SerializedEdge:
    from_node: str
    from_port: str
    to_node: str
    to_port: str


@dataclass
class PipelineDocument:
    version: int
    nodes: list[SerializedNode]
    edges: list[SerializedEdge]


def default_node_config(node_type: str) -> dict[str, Any]:
    if node_type == "ToolInferenceNode":
        return {"tool": "AnomalyDetection", "preset": ""}
    if node_type in {"ThresholdVerdictNode", "ConstantThresholdNode"}:
        return {"threshold": 0.5}
    if node_type == "ToleranceVerdictNode":
        return {"nominal": 0.0, "tolerance": 1.0}
    if node_type == "SourceImageNode":
        return {
            "source_mode": "file",
            "image_path": "",
            "folder": "",
            "index": 0,
        }
    if node_type == "CropRoiNode":
        return {"x": 0.1, "y": 0.1, "width": 0.6, "height": 0.6}
    if node_type == "CombineNode":
        return {"mode": "any_defect"}
    if node_type == "BlobDetectNode":
        return {
            "threshold_mode": "binary",
            "threshold_value": 127.0,
            "connectivity": 8,
            "min_area": 1,
            "max_area": 10_000_000,
        }
    if node_type == "BlobFilterNode":
        return {
            "min_area": 0,
            "max_area": 10_000_000,
            "min_circularity": 0.0,
            "max_circularity": 1.0,
        }
    if node_type == "CaliperDistanceNode":
        return {
            "x1": 0.1,
            "y1": 0.5,
            "x2": 0.9,
            "y2": 0.5,
            "band_width": 3,
            "edge_select": "outer",
            "polarity": "any",
            "min_strength": 10.0,
        }
    if node_type == "CaliperAngleNode":
        return {
            "x1": 0.1,
            "y1": 0.2,
            "x2": 0.9,
            "y2": 0.2,
            "mode": "two_line",
            "r2_x1": 0.2,
            "r2_y1": 0.8,
            "r2_x2": 0.8,
            "r2_y2": 0.2,
            "reference_angle_deg": 0.0,
            "angle_convention": "acute",
            "band_width": 7,
            "min_edge_points": 20,
        }
    if node_type == "CaliperPositionNode":
        return {
            "x1": 0.1,
            "y1": 0.5,
            "x2": 0.9,
            "y2": 0.5,
            "band_width": 3,
            "edge_select": "first",
            "polarity": "any",
            "min_strength": 10.0,
        }
    if node_type == "TemplateMatchNode":
        return {
            "template_path": "",
            "template_image_b64": "",
            "detector": "orb",
            "ratio_threshold": 0.75,
            "min_inliers": 4,
            "max_matches": 10,
            **orb_params_to_config(orb_params_from_config({})),
        }
    if node_type == "ObjectDetectNode":
        from core.object_detection import DEFAULT_CONFIDENCE_THRESHOLD

        return {
            "tool": OBJECT_DETECTION_TOOL,
            "preset": "",
            "confidence": DEFAULT_CONFIDENCE_THRESHOLD,
            "max_detections": 100,
            "class_allowlist": [],
        }
    return {}


def _norm_rect_from_config(config: dict[str, Any]) -> NormRect:
    return NormRect(
        float(config.get("x", 0.1)),
        float(config.get("y", 0.1)),
        float(config.get("width", 0.6)),
        float(config.get("height", 0.6)),
    )


def document_to_dict(doc: PipelineDocument) -> dict[str, Any]:
    return {
        "version": doc.version,
        "nodes": [
            {
                "id": node.id,
                "type": node.type,
                "x": node.x,
                "y": node.y,
                "config": dict(node.config),
            }
            for node in doc.nodes
        ],
        "edges": [
            {
                "from_node": edge.from_node,
                "from_port": edge.from_port,
                "to_node": edge.to_node,
                "to_port": edge.to_port,
            }
            for edge in doc.edges
        ],
    }


def document_from_dict(data: dict[str, Any]) -> PipelineDocument:
    version = int(data.get("version", PIPELINE_VERSION))
    nodes = [
        SerializedNode(
            id=str(item["id"]),
            type=str(item["type"]),
            x=float(item.get("x", 0.0)),
            y=float(item.get("y", 0.0)),
            config=dict(item.get("config") or default_node_config(str(item["type"]))),
        )
        for item in data.get("nodes", [])
    ]
    from core.tools.registry import normalize_tool_inference_config

    for node in nodes:
        if node.type == "ToolInferenceNode":
            normalize_tool_inference_config(node.config)
        if node.type == "ObjectDetectNode":
            from core.tools.registry import normalize_object_detection_config

            normalize_object_detection_config(node.config)
        if node.type == "TemplateMatchNode":
            normalize_template_match_config(node.config)
    edges = [
        SerializedEdge(
            from_node=str(item["from_node"]),
            from_port=str(item["from_port"]),
            to_node=str(item["to_node"]),
            to_port=str(item["to_port"]),
        )
        for item in data.get("edges", [])
    ]
    return PipelineDocument(version=version, nodes=nodes, edges=edges)


def build_runtime_node(
    node: SerializedNode,
    *,
    source_image: Optional[np.ndarray] = None,
    source_images: dict[str, np.ndarray] | None = None,
    loaded_tools: dict[str, LoadedTool] | None = None,
) -> Node:
    if node.type not in NODE_SPECS:
        raise PipelineGraphError(f"Unknown node type: {node.type!r}")
    if loaded_tools is None:
        loaded_tools = {}

    config = {**default_node_config(node.type), **node.config}
    if node.type == "SourceImageNode":
        image = None
        if source_images is not None:
            image = source_images.get(node.id)
        if image is None:
            image = source_image
        if image is None:
            raise PipelineGraphError(
                f"SourceImageNode {node.id!r} has no resolved source image"
            )
        return SourceImageNode(node.id, image)
    if node.type == "CropRoiNode":
        return CropRoiNode(node.id, _norm_rect_from_config(config))
    if node.type == "ToolInferenceNode":
        loaded = loaded_tools.get(node.id)
        if loaded is None:
            raise PipelineGraphError(
                f"ToolInferenceNode {node.id!r} has no loaded tool"
            )
        return ToolInferenceNode(node.id, loaded)
    if node.type == "ThresholdVerdictNode":
        return ThresholdVerdictNode(node.id, float(config["threshold"]))
    if node.type == "ToleranceVerdictNode":
        return ToleranceVerdictNode(
            node.id,
            nominal=float(config.get("nominal", 0.0)),
            tolerance=float(config.get("tolerance", 1.0)),
        )
    if node.type == "CombineNode":
        return CombineNode(node.id, str(config.get("mode", "any_defect")))
    if node.type == "ConstantThresholdNode":
        return ConstantThresholdNode(node.id, float(config["threshold"]))
    if node.type == "ScoreOutputNode":
        return ScoreOutputNode(node.id)
    if node.type == "HeatmapOutputNode":
        return HeatmapOutputNode(node.id)
    if node.type == "BlobOverlayOutputNode":
        return BlobOverlayOutputNode(node.id)
    if node.type == "CaliperMeasurementOutputNode":
        return CaliperMeasurementOutputNode(node.id)
    if node.type == "PoseOutputNode":
        return PoseOutputNode(node.id)
    if node.type == "BlobDetectNode":
        return BlobDetectNode(
            node.id,
            threshold_mode=str(config.get("threshold_mode", "binary")),
            threshold_value=float(config.get("threshold_value", 127.0)),
            connectivity=int(config.get("connectivity", 8)),
            min_area=int(config.get("min_area", 1)),
            max_area=int(config.get("max_area", 10_000_000)),
        )
    if node.type == "BlobFilterNode":
        return BlobFilterNode(
            node.id,
            min_area=int(config.get("min_area", 0)),
            max_area=int(config.get("max_area", 10_000_000)),
            min_circularity=float(config.get("min_circularity", 0.0)),
            max_circularity=float(config.get("max_circularity", 1.0)),
        )
    if node.type == "CaliperDistanceNode":
        return CaliperDistanceNode(
            node.id,
            x1=float(config.get("x1", 0.1)),
            y1=float(config.get("y1", 0.5)),
            x2=float(config.get("x2", 0.9)),
            y2=float(config.get("y2", 0.5)),
            band_width=int(config.get("band_width", 3)),
            edge_select=str(config.get("edge_select", "outer")),
            polarity=str(config.get("polarity", "any")),
            min_strength=float(config.get("min_strength", 10.0)),
        )
    if node.type == "CaliperAngleNode":
        return CaliperAngleNode(
            node.id,
            x1=float(config.get("x1", 0.1)),
            y1=float(config.get("y1", 0.2)),
            x2=float(config.get("x2", 0.9)),
            y2=float(config.get("y2", 0.2)),
            mode=str(config.get("mode", "two_line")),
            r2_x1=float(config.get("r2_x1", 0.2)),
            r2_y1=float(config.get("r2_y1", 0.8)),
            r2_x2=float(config.get("r2_x2", 0.8)),
            r2_y2=float(config.get("r2_y2", 0.2)),
            reference_angle_deg=float(config.get("reference_angle_deg", 0.0)),
            angle_convention=str(config.get("angle_convention", "acute")),
            band_width=int(config.get("band_width", 7)),
            min_edge_points=int(config.get("min_edge_points", 20)),
        )
    if node.type == "CaliperPositionNode":
        return CaliperPositionNode(
            node.id,
            x1=float(config.get("x1", 0.1)),
            y1=float(config.get("y1", 0.5)),
            x2=float(config.get("x2", 0.9)),
            y2=float(config.get("y2", 0.5)),
            band_width=int(config.get("band_width", 3)),
            edge_select=str(config.get("edge_select", "first")),
            polarity=str(config.get("polarity", "any")),
            min_strength=float(config.get("min_strength", 10.0)),
        )
    if node.type == "TemplateMatchNode":
        embedded_config = embed_template_in_config(config)
        loaded = load_tool(
            TEMPLATE_MATCHING_TOOL,
            ToolLoadContext.from_config(embedded_config),
        )
        if not isinstance(loaded, TemplateMatchingLoadedTool):
            raise PipelineGraphError(
                f"TemplateMatchNode {node.id!r}: tool load returned unexpected type"
            )
        detector = str(embedded_config.get("detector", "orb"))
        orb_params = orb_params_from_config(embedded_config) if detector == "orb" else None
        return TemplateMatchNode(
            node.id,
            artifact=loaded.artifact,
            template_path=str(embedded_config.get("template_path", "")),
            template_image_b64=str(embedded_config.get("template_image_b64", "")),
            detector=detector,
            orb_params=orb_params,
            ratio_threshold=loaded.ratio_threshold,
            min_inliers=loaded.min_inliers,
            max_matches=loaded.max_matches,
        )
    if node.type == "ObjectDetectNode":
        from core.tools.registry import normalize_object_detection_config

        normalize_object_detection_config(config)
        preset = str(config.get("preset", "")).strip()
        if not preset:
            raise PipelineGraphError(
                f"ObjectDetectNode {node.id!r} requires a trained model preset"
            )
        loaded = load_tool(
            OBJECT_DETECTION_TOOL,
            ToolLoadContext(preset=preset, config=dict(config)),
        )
        if not isinstance(loaded, ObjectDetectionLoadedTool):
            raise PipelineGraphError(
                f"ObjectDetectNode {node.id!r}: tool load returned unexpected type"
            )
        return ObjectDetectNode(
            node.id,
            detector=loaded,
            preset=preset,
            confidence=float(config.get("confidence", loaded.confidence_threshold)),
            max_detections=int(config.get("max_detections", loaded.max_detections)),
            class_allowlist=[
                int(value) for value in (config.get("class_allowlist") or [])
            ],
        )
    raise PipelineGraphError(f"Unsupported node type: {node.type!r}")


def build_runtime_graph(
    doc: PipelineDocument,
    *,
    source_image: Optional[np.ndarray] = None,
    source_images: dict[str, np.ndarray] | None = None,
    loaded_tools: dict[str, LoadedTool] | None = None,
) -> PipelineGraph:
    if loaded_tools is None:
        loaded_tools = {}
    graph = PipelineGraph()
    for node in doc.nodes:
        graph.add_node(
            build_runtime_node(
                node,
                source_image=source_image,
                source_images=source_images,
                loaded_tools=loaded_tools,
            )
        )
    for edge in doc.edges:
        graph.add_edge(
            Edge(edge.from_node, edge.from_port, edge.to_node, edge.to_port)
        )
    return graph


def node_config_from_runtime(node: Node) -> dict[str, Any]:
    if isinstance(node, ToolInferenceNode):
        return {}
    if isinstance(node, ThresholdVerdictNode):
        return {"threshold": node.threshold}
    if isinstance(node, ToleranceVerdictNode):
        return {"nominal": node.nominal, "tolerance": node.tolerance}
    if isinstance(node, ConstantThresholdNode):
        return {"threshold": node.threshold}
    if isinstance(node, CropRoiNode):
        roi = node.roi
        return {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height}
    if isinstance(node, CombineNode):
        return {"mode": node.mode}
    if isinstance(node, BlobDetectNode):
        return {
            "threshold_mode": node.threshold_mode,
            "threshold_value": node.threshold_value,
            "connectivity": node.connectivity,
            "min_area": node.min_area,
            "max_area": node.max_area,
        }
    if isinstance(node, BlobFilterNode):
        return {
            "min_area": node.min_area,
            "max_area": node.max_area,
            "min_circularity": node.min_circularity,
            "max_circularity": node.max_circularity,
        }
    if isinstance(node, CaliperDistanceNode):
        return {
            "x1": node.x1,
            "y1": node.y1,
            "x2": node.x2,
            "y2": node.y2,
            "band_width": node.band_width,
            "edge_select": node.edge_select,
            "polarity": node.polarity,
            "min_strength": node.min_strength,
        }
    if isinstance(node, CaliperAngleNode):
        return {
            "x1": node.x1,
            "y1": node.y1,
            "x2": node.x2,
            "y2": node.y2,
            "mode": node.mode,
            "r2_x1": node.r2_x1,
            "r2_y1": node.r2_y1,
            "r2_x2": node.r2_x2,
            "r2_y2": node.r2_y2,
            "reference_angle_deg": node.reference_angle_deg,
            "angle_convention": node.angle_convention,
            "band_width": node.band_width,
            "min_edge_points": node.min_edge_points,
        }
    if isinstance(node, CaliperPositionNode):
        return {
            "x1": node.x1,
            "y1": node.y1,
            "x2": node.x2,
            "y2": node.y2,
            "band_width": node.band_width,
            "edge_select": node.edge_select,
            "polarity": node.polarity,
            "min_strength": node.min_strength,
        }
    if isinstance(node, TemplateMatchNode):
        payload = {
            "template_path": node.template_path,
            "template_image_b64": node.template_image_b64,
            "detector": node.detector,
            "ratio_threshold": node.ratio_threshold,
            "min_inliers": node.min_inliers,
            "max_matches": node.max_matches,
        }
        if node.orb_params is not None:
            payload.update(orb_params_to_config(node.orb_params))
        return embed_template_in_config(payload, bgr=node.artifact.template_bgr)
    if isinstance(node, ObjectDetectNode):
        return {
            "tool": OBJECT_DETECTION_TOOL,
            "preset": node.preset,
            "confidence": node.confidence,
            "max_detections": node.max_detections,
            "class_allowlist": list(node.class_allowlist),
        }
    return {}


ToolLoader = Callable[[ToolLoadContext], LoadedTool]

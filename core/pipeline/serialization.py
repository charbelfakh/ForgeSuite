"""UI-agnostic pipeline document serialization and runtime graph building."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.pipeline.graph import Edge, PipelineGraph, PipelineGraphError
from core.pipeline.node import (
    BlobDetectNode,
    BlobFilterNode,
    BlobOverlayOutputNode,
    BlurNode,
    CalibrateMeasurementNode,
    CalibrationConstantNode,
    CaliperAngleNode,
    CaliperDistanceNode,
    CaliperMeasurementOutputNode,
    CaliperPositionNode,
    CircleFitNode,
    ColorPresenceNode,
    ColorThresholdNode,
    CombineNode,
    ConstantThresholdNode,
    ContrastNode,
    CountVerdictNode,
    CropNode,
    DisplayOutputNode,
    FixtureNode,
    HeatmapOutputNode,
    ImageClassifyNode,
    MathNode,
    MorphologyNode,
    Node,
    ObjectDetectNode,
    PoseOutputNode,
    RoiCircleNode,
    RoiCombineNode,
    RoiFreehandNode,
    RoiRectangleNode,
    ScoreOutputNode,
    SourceImageNode,
    TemplateMatchNode,
    TextMatchVerdictNode,
    TextOutputNode,
    TextReadNode,
    ThresholdImageNode,
    ThresholdVerdictNode,
    ToleranceVerdictNode,
    ToolInferenceNode,
)
from core.pipeline.specs import NODE_SPECS
from core.roi import (
    ROI_CIRCLE,
    ROI_FREEHAND,
    ROI_NODE_TYPE_BY_KIND,
    ROI_RECTANGLE,
    default_roi_config,
    default_roi_config_for_node,
    is_roi_node_type,
    normalize_roi_config,
    normalize_roi_config_for_node,
)
from core.template_matching import (
    embed_template_in_config,
    normalize_template_match_config,
    orb_params_from_config,
    orb_params_to_config,
)
from core.tools.base import LoadedTool, ToolLoadContext
from core.tools.object_detection_tool import ObjectDetectionLoadedTool
from core.tools.registry import OBJECT_DETECTION_TOOL, TEMPLATE_MATCHING_TOOL, load_tool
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
    if node_type == "CountVerdictNode":
        return {"expected": 1, "mode": "min", "max_expected": 1}
    if node_type == "CalibrationConstantNode":
        return {"mm_per_px": 1.0}
    if node_type == "TextReadNode":
        return {"mode": "auto"}
    if node_type in ("BarcodeReadNode", "QrCodeReadNode", "OcrReadNode"):
        return {}
    if node_type == "TextMatchVerdictNode":
        return {"pattern": "", "match_mode": "any"}
    if node_type == "BlurNode":
        return {"method": "gaussian", "ksize": 3}
    if node_type == "MorphologyNode":
        return {"op": "open", "ksize": 3, "iterations": 1}
    if node_type == "ThresholdImageNode":
        return {"method": "binary", "thresh": 127.0, "maxval": 255.0, "block_size": 11, "c": 2.0}
    if node_type == "ContrastNode":
        return {"mode": "linear", "alpha": 1.0, "beta": 0.0, "gamma": 1.0, "clip_limit": 2.0, "tile": 8}
    if node_type in {"ColorThresholdNode", "ColorPresenceNode"}:
        return {"h_low": 0, "s_low": 0, "v_low": 0, "h_high": 179, "s_high": 255, "v_high": 255}
    if node_type == "CircleFitNode":
        return {
            "dp": 1.2, "min_dist_frac": 0.25, "param1": 100.0, "param2": 30.0,
            "min_radius_frac": 0.05, "max_radius_frac": 0.5,
        }
    if node_type == "MathNode":
        return {"op": "add"}
    if node_type == "FixtureNode":
        return {"ref_x": 0.5, "ref_y": 0.5, "ref_angle_deg": 0.0, "correct_rotation": True}
    if node_type == "SourceImageNode":
        return {
            "source_mode": "file",
            "image_path": "",
            "folder": "",
            "index": 0,
        }
    if node_type == "CropNode":
        return {}
    if node_type in {"RoiRectangleNode", "RoiCircleNode", "RoiFreehandNode"}:
        return default_roi_config_for_node(node_type)
    if node_type == "RoiCombineNode":
        return {"mode": "intersection"}
    if node_type == "CropRoiNode":
        return default_roi_config()
    if node_type == "CombineNode":
        return {"mode": "all_pass"}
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
    if node_type == "ImageClassifyNode":
        return {"tool": OBJECT_DETECTION_TOOL, "preset": ""}
    return {}


def _roi_config_from_dict(node_type: str, config: dict[str, Any]) -> dict[str, Any]:
    if is_roi_node_type(node_type):
        return normalize_roi_config_for_node(node_type, config)
    return normalize_roi_config(config)


def _migrate_combine_input_edges(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
) -> list[SerializedEdge]:
    """Map legacy multi-wire combine.verdict inputs to verdict_a / verdict_b."""
    combine_ids = {node.id for node in nodes if node.type == "CombineNode"}
    if not combine_ids:
        return edges

    counts: dict[str, int] = {}
    migrated: list[SerializedEdge] = []
    for edge in edges:
        if edge.to_node not in combine_ids or edge.to_port != "verdict":
            migrated.append(edge)
            continue
        index = counts.get(edge.to_node, 0)
        if index >= 2:
            continue
        port = "verdict_a" if index == 0 else "verdict_b"
        counts[edge.to_node] = index + 1
        migrated.append(
            SerializedEdge(edge.from_node, edge.from_port, edge.to_node, port)
        )
    return migrated


def _migrate_crop_roi_nodes(
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
) -> tuple[list[SerializedNode], list[SerializedEdge]]:
    """Split legacy CropRoiNode graphs into Crop + ROI modules."""
    if not any(node.type == "CropRoiNode" for node in nodes):
        return nodes, edges

    nodes_by_id = {node.id: node for node in nodes}
    migrated_nodes: list[SerializedNode] = []
    migrated_edges: list[SerializedEdge] = []
    roi_ids_by_crop: dict[str, str] = {}

    for node in nodes:
        if node.type != "CropRoiNode":
            migrated_nodes.append(node)
            continue

        roi_type = normalize_roi_config(node.config).get("roi_type", ROI_RECTANGLE)
        roi_node_type = ROI_NODE_TYPE_BY_KIND.get(str(roi_type), "RoiRectangleNode")
        roi_id = f"{node.id}_roi"
        while roi_id in nodes_by_id or any(item.id == roi_id for item in migrated_nodes):
            roi_id = f"{roi_id}_roi"
        roi_ids_by_crop[node.id] = roi_id

        migrated_nodes.append(
            SerializedNode(node.id, "CropNode", node.x, node.y, {})
        )
        migrated_nodes.append(
            SerializedNode(
                roi_id,
                roi_node_type,
                node.x - 220.0,
                node.y,
                dict(node.config),
            )
        )

    for edge in edges:
        crop_node = nodes_by_id.get(edge.to_node)
        from_crop = nodes_by_id.get(edge.from_node)
        if crop_node is not None and crop_node.type == "CropRoiNode":
            roi_id = roi_ids_by_crop[crop_node.id]
            if edge.to_port == "image":
                migrated_edges.append(
                    SerializedEdge(edge.from_node, edge.from_port, edge.to_node, "image")
                )
                migrated_edges.append(
                    SerializedEdge(edge.from_node, edge.from_port, roi_id, "image")
                )
                continue
        if from_crop is not None and from_crop.type == "CropRoiNode":
            migrated_edges.append(
                SerializedEdge(edge.from_node, "image", edge.to_node, edge.to_port)
            )
            continue
        migrated_edges.append(edge)

    for crop_id, roi_id in roi_ids_by_crop.items():
        migrated_edges.append(SerializedEdge(roi_id, "roi", crop_id, "roi"))

    return migrated_nodes, migrated_edges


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


def _migrate_legacy_image_ports(edges: list[SerializedEdge]) -> list[SerializedEdge]:
    """Rewrite deprecated roi_image port names to image."""
    migrated: list[SerializedEdge] = []
    for edge in edges:
        migrated.append(
            SerializedEdge(
                from_node=edge.from_node,
                from_port="image" if edge.from_port == "roi_image" else edge.from_port,
                to_node=edge.to_node,
                to_port="image" if edge.to_port == "roi_image" else edge.to_port,
            )
        )
    return migrated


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
    edges = _migrate_legacy_image_ports(
        [
            SerializedEdge(
                from_node=str(item["from_node"]),
                from_port=str(item["from_port"]),
                to_node=str(item["to_node"]),
                to_port=str(item["to_port"]),
            )
            for item in data.get("edges", [])
        ]
    )
    edges = _migrate_combine_input_edges(nodes, edges)
    nodes, edges = _migrate_crop_roi_nodes(nodes, edges)
    return PipelineDocument(version=version, nodes=nodes, edges=edges)


def build_runtime_node(
    node: SerializedNode,
    *,
    source_image: np.ndarray | None = None,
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
    if node.type == "CropNode":
        return CropNode(node.id)
    if node.type == "RoiRectangleNode":
        return RoiRectangleNode(node.id, _roi_config_from_dict(node.type, config))
    if node.type == "RoiCircleNode":
        return RoiCircleNode(node.id, _roi_config_from_dict(node.type, config))
    if node.type == "RoiFreehandNode":
        return RoiFreehandNode(node.id, _roi_config_from_dict(node.type, config))
    if node.type == "RoiCombineNode":
        return RoiCombineNode(
            node.id,
            mode=str(config.get("mode", "intersection")),
        )
    if node.type == "CropRoiNode":
        roi_type = normalize_roi_config(config).get("roi_type", ROI_RECTANGLE)
        if roi_type == ROI_CIRCLE:
            return RoiCircleNode(node.id, _roi_config_from_dict("RoiCircleNode", config))
        if roi_type == ROI_FREEHAND:
            return RoiFreehandNode(node.id, _roi_config_from_dict("RoiFreehandNode", config))
        return RoiRectangleNode(node.id, _roi_config_from_dict("RoiRectangleNode", config))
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
    if node.type == "CountVerdictNode":
        return CountVerdictNode(
            node.id,
            expected=int(config.get("expected", 1)),
            mode=str(config.get("mode", "min")),
            max_expected=int(config.get("max_expected", 1)),
        )
    if node.type == "CombineNode":
        return CombineNode(node.id, str(config.get("mode", "all_pass")))
    if node.type == "CalibrationConstantNode":
        return CalibrationConstantNode(node.id, float(config.get("mm_per_px", 1.0)))
    if node.type == "CalibrateMeasurementNode":
        return CalibrateMeasurementNode(node.id)
    if node.type == "TextReadNode":
        return TextReadNode(node.id, mode=str(config.get("mode", "auto")))
    # Dedicated single-purpose text-read modules: same engine, fixed mode.
    if node.type == "BarcodeReadNode":
        return TextReadNode(node.id, mode="barcode", name="Barcode Read")
    if node.type == "QrCodeReadNode":
        return TextReadNode(node.id, mode="qrcode", name="QR Code Read")
    if node.type == "OcrReadNode":
        return TextReadNode(node.id, mode="ocr", name="Printed Text (OCR)")
    if node.type == "TextMatchVerdictNode":
        return TextMatchVerdictNode(
            node.id,
            pattern=str(config.get("pattern", "")),
            match_mode=str(config.get("match_mode", "any")),
        )
    if node.type == "TextOutputNode":
        return TextOutputNode(node.id)
    if node.type == "BlurNode":
        return BlurNode(node.id, method=str(config.get("method", "gaussian")), ksize=int(config.get("ksize", 3)))
    if node.type == "MorphologyNode":
        return MorphologyNode(
            node.id, op=str(config.get("op", "open")),
            ksize=int(config.get("ksize", 3)), iterations=int(config.get("iterations", 1)),
        )
    if node.type == "ThresholdImageNode":
        return ThresholdImageNode(
            node.id, method=str(config.get("method", "binary")),
            thresh=float(config.get("thresh", 127.0)), maxval=float(config.get("maxval", 255.0)),
            block_size=int(config.get("block_size", 11)), c=float(config.get("c", 2.0)),
        )
    if node.type == "ContrastNode":
        return ContrastNode(
            node.id, mode=str(config.get("mode", "linear")),
            alpha=float(config.get("alpha", 1.0)), beta=float(config.get("beta", 0.0)),
            gamma=float(config.get("gamma", 1.0)), clip_limit=float(config.get("clip_limit", 2.0)),
            tile=int(config.get("tile", 8)),
        )
    if node.type in ("ColorThresholdNode", "ColorPresenceNode"):
        cls = ColorThresholdNode if node.type == "ColorThresholdNode" else ColorPresenceNode
        return cls(
            node.id,
            h_low=int(config.get("h_low", 0)), s_low=int(config.get("s_low", 0)), v_low=int(config.get("v_low", 0)),
            h_high=int(config.get("h_high", 179)), s_high=int(config.get("s_high", 255)), v_high=int(config.get("v_high", 255)),
        )
    if node.type == "CircleFitNode":
        return CircleFitNode(
            node.id, dp=float(config.get("dp", 1.2)), min_dist_frac=float(config.get("min_dist_frac", 0.25)),
            param1=float(config.get("param1", 100.0)), param2=float(config.get("param2", 30.0)),
            min_radius_frac=float(config.get("min_radius_frac", 0.05)),
            max_radius_frac=float(config.get("max_radius_frac", 0.5)),
        )
    if node.type == "MathNode":
        return MathNode(node.id, op=str(config.get("op", "add")))
    if node.type == "FixtureNode":
        return FixtureNode(
            node.id, ref_x=float(config.get("ref_x", 0.5)), ref_y=float(config.get("ref_y", 0.5)),
            ref_angle_deg=float(config.get("ref_angle_deg", 0.0)),
            correct_rotation=bool(config.get("correct_rotation", True)),
        )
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
    if node.type == "DisplayOutputNode":
        return DisplayOutputNode(node.id)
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
    if node.type == "ImageClassifyNode":
        preset = str(config.get("preset", "")).strip()
        if not preset:
            raise PipelineGraphError(
                f"ImageClassifyNode {node.id!r} requires a trained classify model preset"
            )
        loaded = load_tool(
            OBJECT_DETECTION_TOOL,
            ToolLoadContext(preset=preset, config=dict(config)),
        )
        if not isinstance(loaded, ObjectDetectionLoadedTool):
            raise PipelineGraphError(
                f"ImageClassifyNode {node.id!r}: tool load returned unexpected type"
            )
        return ImageClassifyNode(node.id, classifier=loaded, preset=preset)
    raise PipelineGraphError(f"Unsupported node type: {node.type!r}")


def build_runtime_graph(
    doc: PipelineDocument,
    *,
    source_image: np.ndarray | None = None,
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


class _SpecNode:
    """Port-only stand-in for a runtime node, built from ``NODE_SPECS``.

    Lets :func:`build_spec_graph` reuse ``PipelineGraph``'s wiring/kind/cycle
    validation without constructing real nodes (which would load templates,
    presets, and model weights).
    """

    def __init__(self, node_id: str, node_type: str, spec: dict) -> None:
        self.id = node_id
        self.name = spec.get("title", node_type)
        self.input_ports: dict[str, str] = dict(spec.get("inputs", {}))
        self.output_ports: dict[str, str] = dict(spec.get("outputs", {}))


def build_spec_graph(doc: PipelineDocument) -> PipelineGraph:
    """Build a ports-only graph from ``NODE_SPECS`` for *structural* validation.

    Checks node types, duplicate ids, edge references, port kinds, input-port
    occupancy, and (via the caller running ``compute_levels``) acyclicity —
    WITHOUT loading any runtime resources (templates, presets, model weights).
    A document that passes can be placed on the canvas even if some nodes still
    need configuration before a run (mirroring what manual editing allows).
    """
    graph = PipelineGraph()
    for node in doc.nodes:
        spec = NODE_SPECS.get(node.type)
        if spec is None:
            raise PipelineGraphError(f"Unknown node type: {node.type!r}")
        graph.add_node(_SpecNode(node.id, node.type, spec))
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
    if isinstance(node, CountVerdictNode):
        return {
            "expected": node.expected,
            "mode": node.mode,
            "max_expected": node.max_expected,
        }
    if isinstance(node, ConstantThresholdNode):
        return {"threshold": node.threshold}
    if isinstance(node, CalibrationConstantNode):
        return {"mm_per_px": node.mm_per_px}
    if isinstance(node, CalibrateMeasurementNode):
        return {}
    if isinstance(node, TextReadNode):
        return {"mode": node.mode}
    if isinstance(node, TextMatchVerdictNode):
        return {"pattern": node.pattern, "match_mode": node.match_mode}
    if isinstance(node, BlurNode):
        return {"method": node.method, "ksize": node.ksize}
    if isinstance(node, MorphologyNode):
        return {"op": node.op, "ksize": node.ksize, "iterations": node.iterations}
    if isinstance(node, ThresholdImageNode):
        return {
            "method": node.method, "thresh": node.thresh, "maxval": node.maxval,
            "block_size": node.block_size, "c": node.c,
        }
    if isinstance(node, ContrastNode):
        return {
            "mode": node.mode, "alpha": node.alpha, "beta": node.beta,
            "gamma": node.gamma, "clip_limit": node.clip_limit, "tile": node.tile,
        }
    if isinstance(node, (ColorThresholdNode, ColorPresenceNode)):
        return {
            "h_low": node.h_low, "s_low": node.s_low, "v_low": node.v_low,
            "h_high": node.h_high, "s_high": node.s_high, "v_high": node.v_high,
        }
    if isinstance(node, CircleFitNode):
        return {
            "dp": node.dp, "min_dist_frac": node.min_dist_frac, "param1": node.param1,
            "param2": node.param2, "min_radius_frac": node.min_radius_frac,
            "max_radius_frac": node.max_radius_frac,
        }
    if isinstance(node, MathNode):
        return {"op": node.op}
    if isinstance(node, FixtureNode):
        return {
            "ref_x": node.ref_x, "ref_y": node.ref_y,
            "ref_angle_deg": node.ref_angle_deg, "correct_rotation": node.correct_rotation,
        }
    if isinstance(node, CropNode):
        return {}
    if isinstance(node, (RoiRectangleNode, RoiCircleNode, RoiFreehandNode)):
        return dict(node.roi_config)
    if isinstance(node, RoiCombineNode):
        return {"mode": node.mode}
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

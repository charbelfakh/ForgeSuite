"""Pipeline result resolution for the ViewModel (Qt-free)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.caliper_zones import (
    bgr_with_caliper_zones_overlay,
    caliper_scan_bands_from_config,
    is_caliper_node_type,
)
from core.blob_analysis import BlobInfo
from core.caliper import Measurement
from core.object_detection import Detection, format_detection_rows
from core.pipeline.result_visual import bgr_with_roi_overlay
from core.pipeline.serialization import SerializedEdge, SerializedNode
from core import NormRect
from core.pipeline.topology import resolve_caliper_picker_image, upstream_node_ids
from core.pipeline.types import PipelineValue
from core.template_matching import Match


@dataclass(frozen=True)
class PipelineResultView:
    """Resolved payload for the result panel."""

    kind: str
    title: str
    source_node_id: str
    image: np.ndarray | None = None
    heatmap: np.ndarray | None = None
    blob_image: np.ndarray | None = None
    blobs: tuple[BlobInfo, ...] = ()
    blob_count: int = 0
    match_image: np.ndarray | None = None
    matches: tuple[Match, ...] = ()
    match_count: int = 0
    detection_image: np.ndarray | None = None
    detections: tuple[Detection, ...] = ()
    detection_count: int = 0
    detection_rows_text: str | None = None
    measurement_image: np.ndarray | None = None
    measurement: Measurement | None = None
    text: str | None = None


def _detection_model_task(node: SerializedNode | None) -> str | None:
    if node is None or node.type != "ObjectDetectNode":
        return None
    preset = str(node.config.get("preset", "")).strip()
    if not preset:
        return None
    try:
        from core.models.presets import resolve_record_for_preset

        record = resolve_record_for_preset(preset)
    except Exception:
        return None
    if record is None:
        return None
    return str(getattr(record, "task", "") or record.params.get("task") or "detect")


def build_result_title(
    node_id: str,
    node_type: str | None,
    outputs: dict[str, PipelineValue],
) -> str:
    title = f"Result — {node_id}"
    if node_type == "ToolInferenceNode" and "score" in outputs:
        title += f"  (score {float(outputs['score'].data):.4f})"
    elif node_type == "ScoreOutputNode" and "score" in outputs:
        title += f"  (score {float(outputs['score'].data):.6f})"
    elif node_type in {"BlobDetectNode", "BlobFilterNode"} and "count" in outputs:
        title += f"  (blobs {int(outputs['count'].data)})"
    elif node_type == "BlobOverlayOutputNode" and "blob_list" in outputs:
        blobs = outputs["blob_list"].data
        count = len(blobs) if isinstance(blobs, list) else 0
        title += f"  (blobs {count})"
    elif node_type == "TemplateMatchNode" and "count" in outputs:
        title += f"  (matches {int(outputs['count'].data)})"
    elif node_type == "ObjectDetectNode" and "count" in outputs:
        title += f"  (detections {int(outputs['count'].data)})"
    elif "measurement" in outputs:
        measurement = outputs["measurement"].data
        if isinstance(measurement, Measurement):
            title += f"  ({measurement.value:.1f} {measurement.unit})"
    elif "verdict" in outputs:
        passed = bool(outputs["verdict"].data)
        title += f"  ({'PASS' if passed else 'DEFECT'})"
    return title


def _find_upstream_image(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> np.ndarray | None:
    for candidate_id in upstream_node_ids(edges, node_id):
        outputs = node_outputs.get(candidate_id, {})
        for key in ("roi_image", "image"):
            value = outputs.get(key)
            if value is not None and isinstance(value.data, np.ndarray):
                return value.data
    return None


def _blob_overlay_payload(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> tuple[np.ndarray | None, list[BlobInfo], int] | None:
    outputs = node_outputs.get(node_id, {})
    blob_value = outputs.get("blob_list")
    if blob_value is None or not isinstance(blob_value.data, list):
        return None
    blobs = list(blob_value.data)
    count_value = outputs.get("count")
    count = int(count_value.data) if count_value is not None else len(blobs)
    image = _find_upstream_image(node_id, edges, node_outputs)
    return image, blobs, count


def _match_overlay_payload(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> tuple[np.ndarray | None, list[Match], int] | None:
    outputs = node_outputs.get(node_id, {})
    match_value = outputs.get("match_list")
    if match_value is None or not isinstance(match_value.data, list):
        return None
    matches = [item for item in match_value.data if isinstance(item, Match)]
    count_value = outputs.get("count")
    count = int(count_value.data) if count_value is not None else len(matches)
    image = _find_upstream_image(node_id, edges, node_outputs)
    return image, matches, count


def _detection_overlay_payload(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> tuple[np.ndarray | None, list[Detection], int] | None:
    outputs = node_outputs.get(node_id, {})
    detection_value = outputs.get("detection_list")
    if detection_value is None or not isinstance(detection_value.data, list):
        return None
    detections = [item for item in detection_value.data if isinstance(item, Detection)]
    count_value = outputs.get("count")
    count = int(count_value.data) if count_value is not None else len(detections)
    image = _find_upstream_image(node_id, edges, node_outputs)
    return image, detections, count


def _crop_roi_overlay(
    node_id: str,
    nodes_by_id: dict[str, SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> np.ndarray | None:
    node = nodes_by_id.get(node_id)
    if node is None or node.type != "CropRoiNode":
        return None
    roi = NormRect(
        float(node.config.get("x", 0.1)),
        float(node.config.get("y", 0.1)),
        float(node.config.get("width", 0.6)),
        float(node.config.get("height", 0.6)),
    )
    for upstream_id in upstream_node_ids(edges, node_id):
        if upstream_id == node_id:
            continue
        outputs = node_outputs.get(upstream_id, {})
        image_value = outputs.get("image")
        if image_value is not None and isinstance(image_value.data, np.ndarray):
            return bgr_with_roi_overlay(image_value.data, roi)
    return None


def _measurement_result_text(measurement: Measurement) -> str:
    if measurement.measure_type == "angle":
        label = "Angle"
    elif measurement.measure_type == "position":
        label = "Position"
    else:
        label = "Distance"
    return f"{label}\n{measurement.value:.1f} {measurement.unit}"


def _measurement_overlay_payload(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> tuple[np.ndarray | None, Measurement] | None:
    outputs = node_outputs.get(node_id, {})
    measurement_value = outputs.get("measurement")
    if measurement_value is None or not isinstance(measurement_value.data, Measurement):
        return None
    image = _find_upstream_image(node_id, edges, node_outputs)
    return image, measurement_value.data


def _caliper_zone_labels(node_type: str) -> list[str]:
    if node_type == "CaliperAngleNode":
        return ["Region 1", "Region 2"]
    return ["Scan zone"]


def resolve_caliper_zone_preview(
    node_id: str,
    *,
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
    source_images: dict[str, np.ndarray] | None = None,
) -> PipelineResultView | None:
    nodes_by_id = {node.id: node for node in nodes}
    node = nodes_by_id.get(node_id)
    if node is None or not is_caliper_node_type(node.type):
        return None

    image: np.ndarray | None = None
    if node_id in node_outputs:
        image = _find_upstream_image(node_id, edges, node_outputs)
    if image is None and source_images is not None:
        try:
            image = resolve_caliper_picker_image(nodes, edges, node_id, source_images)
        except ValueError:
            return None
    if image is None:
        return None

    bands = caliper_scan_bands_from_config(node.type, node.config)
    overlay = bgr_with_caliper_zones_overlay(
        image,
        bands,
        labels=_caliper_zone_labels(node.type)[: len(bands)],
    )
    return PipelineResultView(
        kind="image",
        title=f"Result — {node_id}  (inspection zones)",
        source_node_id=node_id,
        image=overlay,
        text="Inspection zones",
    )


def resolve_result_for_node(
    node_id: str,
    *,
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> PipelineResultView | None:
    nodes_by_id = {node.id: node for node in nodes}
    detection_payload = _detection_overlay_payload(node_id, edges, node_outputs)
    if detection_payload is not None:
        image, detections, count = detection_payload
        node = nodes_by_id.get(node_id)
        return PipelineResultView(
            kind="detection_overlay",
            title=build_result_title(node_id, node.type if node else None, node_outputs.get(node_id, {})),
            source_node_id=node_id,
            detection_image=image,
            detections=tuple(detections),
            detection_count=count,
            detection_rows_text=format_detection_rows(
                detections,
                count=count,
                model_task=_detection_model_task(node),
            ),
        )

    match_payload = _match_overlay_payload(node_id, edges, node_outputs)
    if match_payload is not None:
        image, matches, count = match_payload
        node = nodes_by_id.get(node_id)
        return PipelineResultView(
            kind="match_overlay",
            title=build_result_title(node_id, node.type if node else None, node_outputs.get(node_id, {})),
            source_node_id=node_id,
            match_image=image,
            matches=tuple(matches),
            match_count=count,
        )

    blob_payload = _blob_overlay_payload(node_id, edges, node_outputs)
    if blob_payload is not None:
        image, blobs, count = blob_payload
        node = nodes_by_id.get(node_id)
        return PipelineResultView(
            kind="blob_overlay",
            title=build_result_title(node_id, node.type if node else None, node_outputs.get(node_id, {})),
            source_node_id=node_id,
            blob_image=image,
            blobs=tuple(blobs),
            blob_count=count,
        )

    measurement_payload = _measurement_overlay_payload(node_id, edges, node_outputs)
    if measurement_payload is not None:
        image, measurement = measurement_payload
        node = nodes_by_id.get(node_id)
        return PipelineResultView(
            kind="measurement_overlay",
            title=build_result_title(node_id, node.type if node else None, node_outputs.get(node_id, {})),
            source_node_id=node_id,
            measurement_image=image,
            measurement=measurement,
            text=_measurement_result_text(measurement),
        )

    node = nodes_by_id.get(node_id)
    if node is not None and is_caliper_node_type(node.type):
        zone_preview = resolve_caliper_zone_preview(
            node_id,
            nodes=nodes,
            edges=edges,
            node_outputs=node_outputs,
        )
        if zone_preview is not None:
            return zone_preview

    node = nodes_by_id.get(node_id)
    if node is not None and node.type == "CropRoiNode":
        overlay = _crop_roi_overlay(node_id, nodes_by_id, edges, node_outputs)
        if overlay is not None:
            return PipelineResultView(
                kind="image",
                title=build_result_title(node_id, node.type, node_outputs.get(node_id, {})),
                source_node_id=node_id,
                image=overlay,
            )

    for candidate_id in upstream_node_ids(edges, node_id):
        outputs = node_outputs.get(candidate_id, {})
        heatmap = outputs.get("heatmap")
        if heatmap is not None and isinstance(heatmap.data, np.ndarray):
            candidate = nodes_by_id.get(candidate_id)
            return PipelineResultView(
                kind="heatmap",
                title=build_result_title(candidate_id, candidate.type if candidate else None, outputs),
                source_node_id=candidate_id,
                heatmap=heatmap.data,
            )

    for candidate_id in upstream_node_ids(edges, node_id):
        outputs = node_outputs.get(candidate_id, {})
        roi_image = outputs.get("roi_image")
        if roi_image is not None and isinstance(roi_image.data, np.ndarray):
            candidate = nodes_by_id.get(candidate_id)
            return PipelineResultView(
                kind="image",
                title=build_result_title(candidate_id, candidate.type if candidate else None, outputs),
                source_node_id=candidate_id,
                image=roi_image.data,
            )
        image = outputs.get("image")
        if image is not None and isinstance(image.data, np.ndarray):
            candidate = nodes_by_id.get(candidate_id)
            return PipelineResultView(
                kind="image",
                title=build_result_title(candidate_id, candidate.type if candidate else None, outputs),
                source_node_id=candidate_id,
                image=image.data,
            )

    outputs = node_outputs.get(node_id, {})
    node = nodes_by_id.get(node_id)
    if "score" in outputs:
        score = float(outputs["score"].data)
        return PipelineResultView(
            kind="text",
            title=build_result_title(node_id, node.type if node else None, outputs),
            source_node_id=node_id,
            text=f"Score\n{score:.6f}",
        )
    if "verdict" in outputs:
        passed = bool(outputs["verdict"].data)
        return PipelineResultView(
            kind="text",
            title=build_result_title(node_id, node.type if node else None, outputs),
            source_node_id=node_id,
            text=f"Verdict\n{'PASS' if passed else 'DEFECT'}",
        )
    return None


def resolve_result_for_full_run(
    *,
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> PipelineResultView | None:
    for node in nodes:
        if node.type == "ObjectDetectNode":
            detection_payload = _detection_overlay_payload(node.id, edges, node_outputs)
            if detection_payload is not None:
                image, detections, count = detection_payload
                return PipelineResultView(
                    kind="detection_overlay",
                    title=build_result_title(node.id, node.type, node_outputs.get(node.id, {})),
                    source_node_id=node.id,
                    detection_image=image,
                    detections=tuple(detections),
                    detection_count=count,
                    detection_rows_text=format_detection_rows(
                        detections,
                        count=count,
                        model_task=_detection_model_task(node),
                    ),
                )

    for node in nodes:
        if node.type == "TemplateMatchNode":
            match_payload = _match_overlay_payload(node.id, edges, node_outputs)
            if match_payload is not None:
                image, matches, count = match_payload
                return PipelineResultView(
                    kind="match_overlay",
                    title=build_result_title(node.id, node.type, node_outputs.get(node.id, {})),
                    source_node_id=node.id,
                    match_image=image,
                    matches=tuple(matches),
                    match_count=count,
                )

    for node in nodes:
        if node.type == "CaliperMeasurementOutputNode":
            measurement_payload = _measurement_overlay_payload(node.id, edges, node_outputs)
            if measurement_payload is not None:
                image, measurement = measurement_payload
                return PipelineResultView(
                    kind="measurement_overlay",
                    title=build_result_title(node.id, node.type, node_outputs.get(node.id, {})),
                    source_node_id=node.id,
                    measurement_image=image,
                    measurement=measurement,
                    text=_measurement_result_text(measurement),
                )

    for node in nodes:
        if node.type == "BlobOverlayOutputNode":
            blob_payload = _blob_overlay_payload(node.id, edges, node_outputs)
            if blob_payload is not None:
                image, blobs, count = blob_payload
                return PipelineResultView(
                    kind="blob_overlay",
                    title=build_result_title(node.id, node.type, node_outputs.get(node.id, {})),
                    source_node_id=node.id,
                    blob_image=image,
                    blobs=tuple(blobs),
                    blob_count=count,
                )

    for node in nodes:
        if node.type not in {"BlobDetectNode", "BlobFilterNode"}:
            continue
        blob_payload = _blob_overlay_payload(node.id, edges, node_outputs)
        if blob_payload is not None:
            image, blobs, count = blob_payload
            return PipelineResultView(
                kind="blob_overlay",
                title=build_result_title(node.id, node.type, node_outputs.get(node.id, {})),
                source_node_id=node.id,
                blob_image=image,
                blobs=tuple(blobs),
                blob_count=count,
            )

    for node in nodes:
        if node.type not in {"ToolInferenceNode", "HeatmapOutputNode"}:
            continue
        outputs = node_outputs.get(node.id, {})
        heatmap = outputs.get("heatmap")
        if heatmap is not None and isinstance(heatmap.data, np.ndarray):
            return PipelineResultView(
                kind="heatmap",
                title=build_result_title(node.id, node.type, outputs),
                source_node_id=node.id,
                heatmap=heatmap.data,
            )

    for node_id, outputs in node_outputs.items():
        roi_image = outputs.get("roi_image")
        if roi_image is not None and isinstance(roi_image.data, np.ndarray):
            node = next((item for item in nodes if item.id == node_id), None)
            return PipelineResultView(
                kind="image",
                title=build_result_title(node_id, node.type if node else None, outputs),
                source_node_id=node_id,
                image=roi_image.data,
            )

    for node_id, outputs in node_outputs.items():
        node = next((item for item in nodes if item.id == node_id), None)
        if "score" in outputs:
            score = float(outputs["score"].data)
            return PipelineResultView(
                kind="text",
                title=build_result_title(node_id, node.type if node else None, outputs),
                source_node_id=node_id,
                text=f"Score\n{score:.6f}",
            )
        if "verdict" in outputs:
            passed = bool(outputs["verdict"].data)
            return PipelineResultView(
                kind="text",
                title=build_result_title(node_id, node.type if node else None, outputs),
                source_node_id=node_id,
                text=f"Verdict\n{'PASS' if passed else 'DEFECT'}",
            )
    return None


def should_update_result_for_node(
    producer_id: str,
    *,
    target_node_id: str | None,
    edges: list[SerializedEdge],
) -> bool:
    if target_node_id is None:
        return True
    if producer_id == target_node_id:
        return True
    return producer_id in upstream_node_ids(edges, target_node_id)

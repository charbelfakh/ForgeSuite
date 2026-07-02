"""Pipeline result resolution for the ViewModel (Qt-free)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from core.blob_analysis import BlobInfo
from core.caliper import Measurement
from core.caliper_zones import (
    bgr_with_caliper_zones_overlay,
    caliper_scan_bands_from_config,
    is_caliper_node_type,
)
from core.object_detection import Detection, format_detection_rows
from core.pipeline.result_visual import bgr_with_roi_overlay
from core.pipeline.serialization import SerializedEdge, SerializedNode
from core.pipeline.topology import (
    resolve_caliper_picker_image,
    resolve_wired_roi_config,
    upstream_node_ids,
)
from core.pipeline.types import PipelineValue
from core.roi import ROI_COMBINE_NODE, is_roi_node_type, normalize_roi_config
from core.template_matching import Match
from core.text_reading import TextResult, draw_text_overlay, format_text_results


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


@dataclass(frozen=True)
class VerdictBanner:
    """Overall PASS/DEFECT summary for the result panel banner."""

    visible: bool
    passed: bool
    text: str


def verdict_banner_state(
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> VerdictBanner:
    """Aggregate a run's outputs into the PASS/DEFECT banner state.

    Reuses :func:`core.pipeline.batch.extract_pipeline_verdict`. The banner is only
    shown when at least one ``verdict`` was produced; otherwise it stays hidden.
    """
    from core.pipeline.batch import extract_pipeline_verdict

    passed, _worst, had_verdict = extract_pipeline_verdict(node_outputs)
    if not had_verdict:
        return VerdictBanner(visible=False, passed=False, text="")
    return VerdictBanner(visible=True, passed=passed, text="PASS" if passed else "DEFECT")


def _debug_value_repr(value: PipelineValue) -> str:
    """A compact, human-readable rendering of one port value for the Debug tab."""
    data = value.data
    kind = value.kind
    if data is None:
        return "None"
    if kind in ("image", "heatmap") and isinstance(data, np.ndarray):
        return f"ndarray shape={tuple(data.shape)} dtype={data.dtype}"
    if kind == "verdict":
        return "PASS" if bool(data) else "DEFECT"
    if kind in ("score", "count", "threshold", "calibration"):
        try:
            return f"{float(data):.6g}"
        except (TypeError, ValueError):
            return str(data)
    if isinstance(data, Measurement):
        return f"{data.value:.4g} {data.unit} ({data.measure_type})"
    if isinstance(data, list):
        preview = ", ".join(_debug_item_repr(item) for item in data[:5])
        suffix = ", …" if len(data) > 5 else ""
        return f"{len(data)} item(s)" + (f": [{preview}{suffix}]" if data else "")
    if isinstance(data, np.ndarray):
        return f"ndarray shape={tuple(data.shape)} dtype={data.dtype}"
    text = str(data)
    return text if len(text) <= 200 else text[:197] + "…"


def _debug_item_repr(item: object) -> str:
    from core.text_reading import TextResult

    if isinstance(item, TextResult):
        return f"[{item.kind}] {item.text!r}"
    if isinstance(item, Measurement):
        return f"{item.value:.4g}{item.unit}"
    text = str(item)
    return text if len(text) <= 60 else text[:57] + "…"


def format_node_debug_text(
    node_id: str,
    node_type: str | None,
    outputs: dict[str, PipelineValue],
) -> str:
    """Render a node's port outputs as a labelled multi-line debug block."""
    header = f"=== {node_id} ({node_type or '?'}) ==="
    if not outputs:
        return f"{header}\n  (no outputs)"
    lines = [header]
    for port, value in outputs.items():
        lines.append(f"  {port}: {value.kind} = {_debug_value_repr(value)}")
    return "\n".join(lines)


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
        for key in ("image",):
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


def _roi_overlay(
    node_id: str,
    nodes_by_id: dict[str, SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> np.ndarray | None:
    node = nodes_by_id.get(node_id)
    if node is None:
        return None
    if node.type == ROI_COMBINE_NODE:
        outputs = node_outputs.get(node_id, {})
        roi_value = outputs.get("roi")
        if roi_value is not None and isinstance(roi_value.data, dict):
            roi = normalize_roi_config(roi_value.data)
        else:
            try:
                roi = resolve_wired_roi_config(nodes_by_id, edges, node_id)
            except ValueError:
                return None
        for port in ("roi_a", "roi_b"):
            image_edge = next(
                (edge for edge in edges if edge.to_node == node_id and edge.to_port == port),
                None,
            )
            if image_edge is None:
                continue
            upstream_id = image_edge.from_node
            upstream = nodes_by_id.get(upstream_id)
            if upstream is not None and is_roi_node_type(upstream.type):
                overlay = _roi_overlay(upstream_id, nodes_by_id, edges, node_outputs)
                if overlay is not None:
                    return bgr_with_roi_overlay(overlay, roi)
        return None
    if not is_roi_node_type(node.type):
        return None
    # Prefer the runtime ROI output (already repositioned by a wired Fixture) so the
    # overlay shows the ROI following the part; fall back to the stored base config.
    runtime_roi = node_outputs.get(node_id, {}).get("roi")
    if runtime_roi is not None and isinstance(runtime_roi.data, dict):
        roi = normalize_roi_config(runtime_roi.data)
    else:
        roi = normalize_roi_config(node.config)
    image_edge = next(
        (edge for edge in edges if edge.to_node == node_id and edge.to_port == "image"),
        None,
    )
    if image_edge is not None:
        outputs = node_outputs.get(image_edge.from_node, {})
        image_value = outputs.get("image")
        if image_value is not None and isinstance(image_value.data, np.ndarray):
            return bgr_with_roi_overlay(image_value.data, roi)
    for upstream_id in upstream_node_ids(edges, node_id):
        if upstream_id == node_id:
            continue
        outputs = node_outputs.get(upstream_id, {})
        image_value = outputs.get("image")
        if image_value is not None and isinstance(image_value.data, np.ndarray):
            return bgr_with_roi_overlay(image_value.data, roi)
    return None


def _text_payload(
    node_id: str,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> tuple[np.ndarray | None, list[TextResult], int] | None:
    outputs = node_outputs.get(node_id, {})
    text_value = outputs.get("text_list")
    if text_value is None or not isinstance(text_value.data, list):
        return None
    results = [item for item in text_value.data if isinstance(item, TextResult)]
    count_value = outputs.get("count")
    count = int(count_value.data) if count_value is not None else len(results)
    image = _find_upstream_image(node_id, edges, node_outputs)
    return image, results, count


def _text_result_view(
    node_id: str,
    node_type: str | None,
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> "PipelineResultView | None":
    payload = _text_payload(node_id, edges, node_outputs)
    if payload is None:
        return None
    image, results, count = payload
    title = f"Result — {node_id}  (text {count})"
    listing = format_text_results(results)
    if image is not None:
        # Boxes on the image, decoded strings listed separately (never overlaid).
        return PipelineResultView(
            kind="text_overlay",
            title=title,
            source_node_id=node_id,
            image=draw_text_overlay(image, results),
            text=listing,
        )
    # No upstream image available — fall back to a plain text listing.
    return PipelineResultView(
        kind="text",
        title=title,
        source_node_id=node_id,
        text=listing,
    )


def _measurement_result_text(measurement: Measurement) -> str:
    if measurement.measure_type == "angle":
        label = "Angle"
    elif measurement.measure_type == "position":
        label = "Position"
    elif measurement.measure_type in ("diameter", "radius"):
        label = measurement.measure_type.capitalize()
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


def _display_source_id(node_id: str, edges: list[SerializedEdge]) -> str | None:
    """The node feeding a Display Output node's wildcard ``value`` port, if any."""
    for edge in edges:
        if edge.to_node == node_id and edge.to_port == "value":
            return edge.from_node
    return None


def resolve_result_for_node(
    node_id: str,
    *,
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> PipelineResultView | None:
    nodes_by_id = {node.id: node for node in nodes}

    # Display Output is a generic tap: render whatever feeds it by delegating to
    # the upstream source's own resolution (works for any payload kind).
    node = nodes_by_id.get(node_id)
    if node is not None and node.type == "DisplayOutputNode":
        source_id = _display_source_id(node_id, edges)
        if source_id is not None:
            view = resolve_result_for_node(
                source_id, nodes=nodes, edges=edges, node_outputs=node_outputs
            )
            if view is not None:
                # Re-attribute to the Display node so the panel header reflects it,
                # keeping any "(text 1)" / "(score …)" suffix from the source title.
                title = view.title.replace(source_id, node_id, 1)
                if title == view.title:
                    title = f"Result — {node_id}"
                return replace(view, title=title, source_node_id=node_id)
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
    text_view = _text_result_view(node_id, node.type if node else None, edges, node_outputs)
    if text_view is not None:
        return text_view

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
    if node is not None and (is_roi_node_type(node.type) or node.type == ROI_COMBINE_NODE):
        overlay = _roi_overlay(node_id, nodes_by_id, edges, node_outputs)
        if overlay is not None:
            return PipelineResultView(
                kind="image",
                title=build_result_title(node_id, node.type, node_outputs.get(node_id, {})),
                source_node_id=node_id,
                image=overlay,
            )

    node = nodes_by_id.get(node_id)
    if node is not None and node.type == "CropNode":
        outputs = node_outputs.get(node_id, {})
        image_value = outputs.get("image")
        if image_value is not None and isinstance(image_value.data, np.ndarray):
            return PipelineResultView(
                kind="image",
                title=build_result_title(node_id, node.type, outputs),
                source_node_id=node_id,
                image=image_value.data,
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
    return _own_scalar_result_view(node_id, node.type if node else None, outputs)


def _own_scalar_result_view(
    node_id: str,
    node_type: str | None,
    outputs: dict[str, PipelineValue],
) -> "PipelineResultView | None":
    """A text view of a node's own scalar readout (class / score / verdict), or None.

    This is the node's *own* result, independent of any upstream image/heatmap
    fallback — used to make an end module (e.g. a verdict node) show its own value.
    """
    if node_type == "ImageClassifyNode" and "label" in outputs:
        label = str(outputs["label"].data)
        confidence = float(outputs["score"].data) if "score" in outputs else 0.0
        return PipelineResultView(
            kind="text",
            title=build_result_title(node_id, node_type, outputs),
            source_node_id=node_id,
            text=f"Class\n{label}\n{confidence * 100:.1f}%",
        )
    if "score" in outputs:
        score = float(outputs["score"].data)
        return PipelineResultView(
            kind="text",
            title=build_result_title(node_id, node_type, outputs),
            source_node_id=node_id,
            text=f"Score\n{score:.6f}",
        )
    if "verdict" in outputs:
        passed = bool(outputs["verdict"].data)
        return PipelineResultView(
            kind="text",
            title=build_result_title(node_id, node_type, outputs),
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
    # An explicit Display Output node is the user's chosen result — prefer it,
    # delegating to whatever feeds it.
    for node in nodes:
        if node.type == "DisplayOutputNode":
            view = resolve_result_for_node(
                node.id, nodes=nodes, edges=edges, node_outputs=node_outputs
            )
            if view is not None:
                return view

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
        if node.type not in {
            "TextReadNode", "BarcodeReadNode", "QrCodeReadNode", "OcrReadNode", "TextOutputNode",
        }:
            continue
        text_view = _text_result_view(node.id, node.type, edges, node_outputs)
        if text_view is not None:
            return text_view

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
        image = outputs.get("image")
        if image is not None and isinstance(image.data, np.ndarray):
            node = next((item for item in nodes if item.id == node_id), None)
            return PipelineResultView(
                kind="image",
                title=build_result_title(node_id, node.type if node else None, outputs),
                source_node_id=node_id,
                image=image.data,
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


def resolve_results_for_full_run(
    *,
    nodes: list[SerializedNode],
    edges: list[SerializedEdge],
    node_outputs: dict[str, dict[str, PipelineValue]],
) -> list[PipelineResultView]:
    """Resolve one result view per *end module* (a node with no outgoing edge).

    Every terminal node that produced output is rendered, in document order, so
    the result panel can stack them. Terminals that resolve to nothing (e.g. a
    node whose payload has no visual representation) are skipped.
    """
    from core.pipeline.topology import terminal_node_ids

    nodes_by_id = {node.id: node for node in nodes}
    views: list[PipelineResultView] = []
    for node_id in terminal_node_ids(nodes, edges):
        if node_id not in node_outputs:
            continue
        view = resolve_result_for_node(
            node_id, nodes=nodes, edges=edges, node_outputs=node_outputs
        )
        # An end module should show its *own* result. If resolution fell back to an
        # upstream image/heatmap (attributed to another node), prefer the terminal's
        # own scalar readout (verdict / score / class) instead.
        if view is None or view.source_node_id != node_id:
            node = nodes_by_id.get(node_id)
            own = _own_scalar_result_view(
                node_id, node.type if node else None, node_outputs.get(node_id, {})
            )
            if own is not None:
                view = own
        if view is not None:
            views.append(view)
    return views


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

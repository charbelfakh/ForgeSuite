"""Static node port specifications for pipeline graphs."""

from __future__ import annotations

from core.pipeline.types import PipelineTypeError

NODE_SPECS: dict[str, dict] = {
    "SourceImageNode": {
        "title": "Source Image",
        "inputs": {},
        "outputs": {"image": "image"},
    },
    "CropRoiNode": {
        "title": "Crop ROI",
        "inputs": {"image": "image"},
        "outputs": {"roi_image": "roi_image"},
    },
    "ToolInferenceNode": {
        "title": "Anomaly Detection",
        "inputs": {"roi_image": "roi_image"},
        "outputs": {"score": "score", "heatmap": "heatmap"},
    },
    "ThresholdVerdictNode": {
        "title": "Threshold Verdict",
        "inputs": {"score": "score", "threshold": "threshold"},
        "outputs": {"verdict": "verdict"},
    },
    "ToleranceVerdictNode": {
        "title": "Tolerance Verdict",
        "inputs": {"score": "score"},
        "outputs": {"verdict": "verdict"},
    },
    "CombineNode": {
        "title": "Combine Verdicts",
        "inputs": {"verdict": "verdict"},
        "outputs": {"verdict": "verdict"},
    },
    "ConstantThresholdNode": {
        "title": "Constant Threshold",
        "inputs": {},
        "outputs": {"threshold": "threshold"},
    },
    "ScoreOutputNode": {
        "title": "Score Output",
        "inputs": {"score": "score"},
        "outputs": {"score": "score"},
    },
    "HeatmapOutputNode": {
        "title": "Heatmap Output",
        "inputs": {"heatmap": "heatmap"},
        "outputs": {"heatmap": "heatmap"},
    },
    "BlobOverlayOutputNode": {
        "title": "Blob Output",
        "inputs": {"blob_list": "blob_list"},
        "outputs": {"blob_list": "blob_list"},
    },
    "CaliperMeasurementOutputNode": {
        "title": "Measurement Output",
        "inputs": {"measurement": "measurement"},
        "outputs": {"measurement": "measurement"},
    },
    "PoseOutputNode": {
        "title": "Output Pose",
        "inputs": {"pose": "pose"},
        "outputs": {"pose": "pose"},
    },
    "BlobDetectNode": {
        "title": "Blob Detect",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"blob_list": "blob_list", "count": "count"},
    },
    "BlobFilterNode": {
        "title": "Blob Filter",
        "inputs": {"blob_list": "blob_list"},
        "outputs": {"blob_list": "blob_list", "count": "count"},
    },
    "CaliperDistanceNode": {
        "title": "Caliper Distance",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "CaliperAngleNode": {
        "title": "Caliper Angle",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "CaliperPositionNode": {
        "title": "Caliper Position",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "TemplateMatchNode": {
        "title": "Template Match",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"match_list": "match_list", "count": "count", "pose": "pose"},
    },
    "ObjectDetectNode": {
        "title": "Object Detect",
        "inputs": {"image": "image", "roi_image": "roi_image"},
        "outputs": {"detection_list": "detection_list", "count": "count"},
    },
}

PALETTE_NODE_TYPES = [
    "SourceImageNode",
    "CropRoiNode",
    "ToolInferenceNode",
    "ThresholdVerdictNode",
    "ToleranceVerdictNode",
    "CombineNode",
    "ConstantThresholdNode",
    "ScoreOutputNode",
    "HeatmapOutputNode",
    "CaliperMeasurementOutputNode",
]


def get_node_spec(node_type: str) -> dict:
    try:
        return NODE_SPECS[node_type]
    except KeyError as exc:
        raise KeyError(f"Unknown node type: {node_type!r}") from exc


def validate_port_connection(output_kind: str, input_kind: str) -> None:
    """Raise PipelineTypeError when port kinds do not match."""
    if output_kind != input_kind:
        raise PipelineTypeError(
            f"Port kind mismatch: {output_kind!r} -> {input_kind!r}"
        )


def validate_node_connection(
    from_node_type: str,
    from_port: str,
    to_node_type: str,
    to_port: str,
) -> None:
    """Validate a proposed edge between two node types and port names."""
    from_spec = get_node_spec(from_node_type)
    to_spec = get_node_spec(to_node_type)
    if from_port not in from_spec["outputs"]:
        raise PipelineTypeError(
            f"Node type {from_node_type!r} has no output port {from_port!r}"
        )
    if to_port not in to_spec["inputs"]:
        raise PipelineTypeError(
            f"Node type {to_node_type!r} has no input port {to_port!r}"
        )
    validate_port_connection(
        from_spec["outputs"][from_port],
        to_spec["inputs"][to_port],
    )

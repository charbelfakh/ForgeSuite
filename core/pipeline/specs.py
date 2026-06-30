"""Static node port specifications for pipeline graphs."""

from __future__ import annotations

from core.pipeline.types import ANY_KIND, PipelineTypeError

NODE_SPECS: dict[str, dict] = {
    "SourceImageNode": {
        "title": "Source Image",
        "description": "Load a single image file or cycle through images in a folder.",
        "inputs": {},
        "outputs": {"image": "image"},
    },
    "CropNode": {
        "title": "Crop",
        "description": "Crop the incoming image using a wired ROI definition.",
        "inputs": {"image": "image", "roi": "roi"},
        "outputs": {"image": "image"},
    },
    "RoiRectangleNode": {
        "title": "ROI Rectangle",
        "description": "Define a rotatable rectangular region of interest on a wired image.",
        "id_prefix": "roirectangle",
        "inputs": {"image": "image", "fixture": "fixture"},
        "outputs": {"roi": "roi"},
    },
    "RoiCircleNode": {
        "title": "ROI Circle",
        "description": "Define a circular region of interest on a wired image.",
        "id_prefix": "roicircle",
        "inputs": {"image": "image", "fixture": "fixture"},
        "outputs": {"roi": "roi"},
    },
    "RoiFreehandNode": {
        "title": "ROI Free-hand",
        "description": "Define a free-hand polygon region of interest on a wired image.",
        "id_prefix": "roifreehand",
        "inputs": {"image": "image", "fixture": "fixture"},
        "outputs": {"roi": "roi"},
    },
    "RoiCombineNode": {
        "title": "ROI Combine",
        "description": (
            "Merge two wired ROIs using each part's inner/outer keep rule. "
            "Intersection = keep where both rules apply; Union = keep where either applies."
        ),
        "id_prefix": "roicombine",
        "inputs": {"roi_a": "roi", "roi_b": "roi"},
        "outputs": {"roi": "roi"},
    },
    "ToolInferenceNode": {
        "title": "Anomaly Detection",
        "description": "Run a trained anomaly model and output score plus heatmap.",
        "id_prefix": "anomalydetection",
        "inputs": {"image": "image"},
        "outputs": {"score": "score", "heatmap": "heatmap"},
    },
    "ThresholdVerdictNode": {
        "title": "Threshold Verdict",
        "description": "Compare an anomaly score against a threshold and emit PASS/DEFECT.",
        "inputs": {"score": "score", "threshold": "threshold"},
        "outputs": {"verdict": "verdict"},
    },
    "ToleranceVerdictNode": {
        "title": "Tolerance Verdict",
        "description": "Pass when a measured value is within a nominal tolerance band.",
        "inputs": {"score": "score"},
        "outputs": {"verdict": "verdict"},
    },
    "CountVerdictNode": {
        "title": "Count Verdict",
        "description": "Compare an input count against an expected quantity (exact / min / range).",
        "inputs": {"count": "count"},
        "outputs": {"verdict": "verdict"},
    },
    "CombineNode": {
        "title": "Combine Verdicts",
        "description": "Merge up to two verdict inputs into one combined PASS/DEFECT.",
        "inputs": {"verdict_a": "verdict", "verdict_b": "verdict"},
        "outputs": {"verdict": "verdict"},
    },
    "ConstantThresholdNode": {
        "title": "Constant Threshold",
        "description": "Emit a fixed threshold value for downstream verdict nodes.",
        "inputs": {},
        "outputs": {"threshold": "threshold"},
    },
    "CalibrationConstantNode": {
        "title": "Calibration",
        "description": "Emit a pixel→mm calibration (mm per pixel) for measurement conversion.",
        "inputs": {},
        "outputs": {"calibration": "calibration"},
    },
    "CalibrateMeasurementNode": {
        "title": "Calibrate Measurement",
        "description": "Convert a caliper measurement to millimetres using a wired calibration.",
        "inputs": {"measurement": "measurement", "calibration": "calibration"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "ScoreOutputNode": {
        "title": "Score Output",
        "description": "Display or tap an anomaly score in the result panel.",
        "inputs": {"score": "score"},
        "outputs": {"score": "score"},
    },
    "HeatmapOutputNode": {
        "title": "Heatmap Output",
        "description": "Display or tap an anomaly heatmap in the result panel.",
        "inputs": {"heatmap": "heatmap"},
        "outputs": {"heatmap": "heatmap"},
    },
    "BlobOverlayOutputNode": {
        "title": "Blob Output",
        "description": "Display detected blobs with overlays in the result panel.",
        "inputs": {"blob_list": "blob_list"},
        "outputs": {"blob_list": "blob_list"},
    },
    "CaliperMeasurementOutputNode": {
        "title": "Measurement Output",
        "description": "Display a caliper measurement overlay in the result panel.",
        "inputs": {"measurement": "measurement"},
        "outputs": {"measurement": "measurement"},
    },
    "PoseOutputNode": {
        "title": "Output Pose",
        "description": "Display object pose or template-match orientation in the result panel.",
        "inputs": {"pose": "pose"},
        "outputs": {"pose": "pose"},
    },
    "DisplayOutputNode": {
        "title": "Display Output",
        "description": "Accept any node output and show its result in the panel — wire anything in.",
        "inputs": {"value": ANY_KIND},
        "outputs": {"value": ANY_KIND},
    },
    "BlobDetectNode": {
        "title": "Blob Detect",
        "description": "Find connected components using threshold and morphology settings.",
        "inputs": {"image": "image"},
        "outputs": {"blob_list": "blob_list", "count": "count"},
    },
    "BlobFilterNode": {
        "title": "Blob Filter",
        "description": "Filter blobs by area, circularity, and related shape rules.",
        "inputs": {"blob_list": "blob_list"},
        "outputs": {"blob_list": "blob_list", "count": "count"},
    },
    "CaliperDistanceNode": {
        "title": "Caliper Distance",
        "description": "Measure pixel distance between two edges along a scan band.",
        "inputs": {"image": "image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "CaliperAngleNode": {
        "title": "Caliper Angle",
        "description": "Measure angle from fitted edge lines in one or two scan bands.",
        "inputs": {"image": "image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "CaliperPositionNode": {
        "title": "Caliper Position",
        "description": "Locate a single edge position along a directed scan line.",
        "inputs": {"image": "image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "TemplateMatchNode": {
        "title": "Template Match",
        "description": "Match a prepared template (ORB/RANSAC) against the image; flat textured parts.",
        "inputs": {"image": "image"},
        "outputs": {"match_list": "match_list", "count": "count", "pose": "pose"},
    },
    "ObjectDetectNode": {
        "title": "Object Detect",
        "description": "Run a trained YOLO model (detect / OBB / segment); outputs detections and the strongest object's pose.",
        "inputs": {"image": "image"},
        "outputs": {"detection_list": "detection_list", "count": "count", "pose": "pose"},
    },
    "ImageClassifyNode": {
        "title": "Image Classify",
        "description": "Classify the whole image with a trained YOLO-cls model → class + score.",
        "inputs": {"image": "image"},
        "outputs": {"score": "score", "label": "label"},
    },
    "TextReadNode": {
        "title": "Text Read",
        "description": "Read text/barcodes (OCR via pytesseract, barcodes via pyzbar; optional backends).",
        "inputs": {"image": "image"},
        "outputs": {"text_list": "text_list", "count": "count"},
    },
    "BarcodeReadNode": {
        "title": "Barcode Read",
        "description": "Decode 1D barcodes (Code128, EAN, UPC, …) via pyzbar; excludes QR codes.",
        "inputs": {"image": "image"},
        "outputs": {"text_list": "text_list", "count": "count"},
    },
    "QrCodeReadNode": {
        "title": "QR Code Read",
        "description": "Decode QR codes via pyzbar.",
        "inputs": {"image": "image"},
        "outputs": {"text_list": "text_list", "count": "count"},
    },
    "OcrReadNode": {
        "title": "Printed Text (OCR)",
        "description": "Read printed text via pytesseract / Tesseract OCR.",
        "inputs": {"image": "image"},
        "outputs": {"text_list": "text_list", "count": "count"},
    },
    "TextMatchVerdictNode": {
        "title": "Text Match Verdict",
        "description": "Pass/defect by matching recovered text against a regex (any / all / none).",
        "inputs": {"text_list": "text_list"},
        "outputs": {"verdict": "verdict"},
    },
    "TextOutputNode": {
        "title": "Text Output",
        "description": "Display recovered text/barcode results in the result panel.",
        "inputs": {"text_list": "text_list"},
        "outputs": {"text_list": "text_list"},
    },
    "BlurNode": {
        "title": "Blur",
        "description": "Smooth the image (Gaussian or median) to reduce noise.",
        "inputs": {"image": "image"},
        "outputs": {"image": "image"},
    },
    "MorphologyNode": {
        "title": "Morphology",
        "description": "Erode / dilate / open / close to clean up shapes and gaps.",
        "inputs": {"image": "image"},
        "outputs": {"image": "image"},
    },
    "ThresholdImageNode": {
        "title": "Threshold Image",
        "description": "Binarize the image (binary / inverse / Otsu / adaptive).",
        "inputs": {"image": "image"},
        "outputs": {"image": "image"},
    },
    "ContrastNode": {
        "title": "Contrast",
        "description": "Normalize brightness / contrast / gamma, or apply CLAHE.",
        "inputs": {"image": "image"},
        "outputs": {"image": "image"},
    },
    "ColorThresholdNode": {
        "title": "Color Threshold",
        "description": "Segment pixels within an HSV color band → mask image.",
        "inputs": {"image": "image"},
        "outputs": {"image": "image"},
    },
    "ColorPresenceNode": {
        "title": "Color Presence",
        "description": "Fraction of the image matching an HSV color band → score.",
        "inputs": {"image": "image"},
        "outputs": {"score": "score", "image": "image"},
    },
    "CircleFitNode": {
        "title": "Circle Fit",
        "description": "Fit the dominant circle (Hough) → diameter measurement.",
        "inputs": {"image": "image"},
        "outputs": {"measurement": "measurement", "value": "score"},
    },
    "MathNode": {
        "title": "Math",
        "description": "Combine two scores arithmetically (add/sub/mul/div/min/max).",
        "inputs": {"a": "score", "b": "score"},
        "outputs": {"score": "score"},
    },
    "FixtureNode": {
        "title": "Fixture",
        "description": "Turn a located pose into a transform that makes downstream ROIs follow the part.",
        "inputs": {"pose": "pose"},
        "outputs": {"fixture": "fixture"},
    },
}

PALETTE_NODE_TYPES = [
    "SourceImageNode",
    "CropNode",
    "RoiRectangleNode",
    "RoiCircleNode",
    "RoiFreehandNode",
    "RoiCombineNode",
    "ToolInferenceNode",
    "ThresholdVerdictNode",
    "ToleranceVerdictNode",
    "CountVerdictNode",
    "CombineNode",
    "ConstantThresholdNode",
    "CalibrationConstantNode",
    "CalibrateMeasurementNode",
    "ScoreOutputNode",
    "HeatmapOutputNode",
    "CaliperMeasurementOutputNode",
    "DisplayOutputNode",
    "ImageClassifyNode",
    "BarcodeReadNode",
    "QrCodeReadNode",
    "OcrReadNode",
    "TextMatchVerdictNode",
    "TextOutputNode",
    "BlurNode",
    "MorphologyNode",
    "ThresholdImageNode",
    "ContrastNode",
    "ColorThresholdNode",
    "ColorPresenceNode",
    "CircleFitNode",
    "MathNode",
    "FixtureNode",
]


# Mode-dependent parameter visibility (backend-authoritative).
# Maps node type → (mode config key, {mode value: params shown only for that mode}).
# A parameter listed under ANY mode is "mode-controlled" and is hidden unless the
# active mode lists it; parameters never listed here are always shown.
NODE_MODE_PARAMS: dict[str, tuple[str, dict[str, tuple[str, ...]]]] = {
    "ContrastNode": ("mode", {
        "linear": ("alpha", "beta"),
        "gamma": ("gamma",),
        "clahe": ("clip_limit",),
    }),
    "ThresholdImageNode": ("method", {
        "binary": ("thresh",),
        "binary_inv": ("thresh",),
        "otsu": (),
        "adaptive": ("block_size", "c"),
    }),
    "CountVerdictNode": ("mode", {
        "min": (),
        "exact": (),
        "range": ("max_expected",),
    }),
}


# Human-facing labels for each mode value, in display order. Values MUST match
# the mode keys in NODE_MODE_PARAMS (the property dialog builds its mode selector
# from this so the vocabulary lives in one place).
NODE_MODE_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    "ContrastNode": (("Linear", "linear"), ("Gamma", "gamma"), ("CLAHE", "clahe")),
    "ThresholdImageNode": (
        ("Binary", "binary"),
        ("Binary inverse", "binary_inv"),
        ("Otsu", "otsu"),
        ("Adaptive", "adaptive"),
    ),
    "CountVerdictNode": (
        ("At least (min)", "min"),
        ("Exactly", "exact"),
        ("In range", "range"),
    ),
}


def mode_choices(node_type: str) -> list[tuple[str, str]]:
    """(label, value) options for a node's mode selector, in display order."""
    return list(NODE_MODE_CHOICES.get(node_type, ()))


def mode_field_for(node_type: str) -> str | None:
    """The config key whose value selects the active mode, or None if not mode-based."""
    entry = NODE_MODE_PARAMS.get(node_type)
    return entry[0] if entry else None


def hidden_params_for_mode(node_type: str, mode_value: str) -> set[str]:
    """Parameters that should be hidden for *mode_value* on *node_type*."""
    entry = NODE_MODE_PARAMS.get(node_type)
    if entry is None:
        return set()
    _field, modes = entry
    controlled: set[str] = set()
    for params in modes.values():
        controlled.update(params)
    return controlled - set(modes.get(mode_value, ()))


def get_node_spec(node_type: str) -> dict:
    try:
        return NODE_SPECS[node_type]
    except KeyError as exc:
        raise KeyError(f"Unknown node type: {node_type!r}") from exc


def node_description(node_type: str) -> str:
    """Brief palette tooltip text for a node type."""
    return str(get_node_spec(node_type).get("description", ""))


def default_node_id_prefix(node_type: str) -> str:
    """Default id prefix for auto-generated node names (e.g. anomalydetection_1)."""
    spec = get_node_spec(node_type)
    custom = spec.get("id_prefix")
    if custom:
        return str(custom)
    return node_type.replace("Node", "").lower()


def validate_port_connection(output_kind: str, input_kind: str) -> None:
    """Raise PipelineTypeError when port kinds do not match.

    An ``"any"`` port on either side is a wildcard and connects to any kind
    (used by the generic Display Output node).
    """
    if output_kind == ANY_KIND or input_kind == ANY_KIND:
        return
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


def input_port_occupied_error(
    to_node_id: str,
    to_port: str,
    *,
    to_node_type: str | None = None,
) -> str:
    label = to_node_type or to_node_id
    return f"Input port {to_port!r} on {label} is already connected."

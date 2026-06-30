"""Built-in pipeline nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from core import (
    NormRect,
    count_in_spec,
    measurement_in_tolerance,
    normalize_map,
    verdict_passed,
)
from core.caliper import (
    Calibration,
    Measurement,
    ScanLine,
    calibrate_measurement,
    measure_angle,
    measure_distance,
    measure_position,
)
from core.roi import (
    crop_from_roi_config,
    default_roi_config_for_node,
    fixed_roi_type_for_node,
    normalize_roi_config,
    normalize_roi_config_for_node,
    rectangle_config_from_norm_rect,
    transform_roi_config,
)
from core.tools.base import LoadedTool
from core.blob_analysis import BlobInfo, detect_blobs, filter_blobs
from core.text_reading import TextResult, read_text, text_matches
from core.preprocess import adjust_contrast, blur, morphology, threshold_image
from core.color_tools import color_fraction, color_mask, mask_to_bgr
from core.geometry import fit_circle
from core.fixture import FixtureReference, FixtureTransform, fixture_transform
from core.template_matching import Pose
from core.template_matching import (
    TemplateArtifact,
    best_pose,
    match as match_template,
    prepare_template,
    OrbDetectorParams,
)
from core.pipeline.types import PipelineTypeError, PipelineValue, validate_node_inputs, validate_value_kind


class Node(ABC):
    """Base class for pipeline graph nodes."""

    def __init__(
        self,
        node_id: str,
        name: str,
        input_ports: dict[str, str],
        output_ports: dict[str, str],
        *,
        optional_inputs: set[str] | None = None,
    ):
        self.id = node_id
        self.name = name
        self.input_ports = dict(input_ports)
        self.output_ports = dict(output_ports)
        self.optional_inputs = set(optional_inputs or set())
        self.last_run_ms: float | None = None

    @abstractmethod
    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        raise NotImplementedError


class SourceImageNode(Node):
    def __init__(self, node_id: str, image: np.ndarray, name: str = "Source Image"):
        super().__init__(node_id, name, {}, {"image": "image"})
        self._image = image

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        return {"image": PipelineValue("image", self._image)}


class CropNode(Node):
    def __init__(self, node_id: str, name: str = "Crop"):
        super().__init__(
            node_id,
            name,
            {"image": "image", "roi": "roi"},
            {"image": "image"},
        )

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        image_value = inputs["image"]
        roi_value = inputs["roi"]
        if not isinstance(image_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} image input must be a single wire")
        if not isinstance(roi_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} roi input must be a single wire")
        bgr = image_value.data
        if not isinstance(bgr, np.ndarray):
            raise TypeError(f"Node {self.id!r} expected numpy image input")
        if not isinstance(roi_value.data, dict):
            raise TypeError(f"Node {self.id!r} expected ROI config dict input")
        crop = crop_from_roi_config(bgr, roi_value.data)
        if crop is None:
            raise ValueError(f"Node {self.id!r} ROI crop too small or invalid")
        return {"image": PipelineValue("image", crop)}


class _RoiDefinitionNode(Node):
    def __init__(
        self,
        node_id: str,
        node_type: str,
        roi_config: NormRect | dict | None = None,
        *,
        name: str,
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image", "fixture": "fixture"},
            {"roi": "roi"},
            optional_inputs={"fixture"},
        )
        if isinstance(roi_config, NormRect):
            self.roi_config = rectangle_config_from_norm_rect(roi_config)
        elif roi_config is None:
            self.roi_config = default_roi_config_for_node(node_type)
        else:
            self.roi_config = normalize_roi_config_for_node(node_type, roi_config)
        self.roi_config["roi_type"] = fixed_roi_type_for_node(node_type)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(
            inputs, self.input_ports, node_id=self.id, optional_ports=self.optional_inputs
        )
        image_value = inputs["image"]
        if not isinstance(image_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} image input must be a single wire")
        if not isinstance(image_value.data, np.ndarray):
            raise TypeError(f"Node {self.id!r} expected numpy image input")
        roi_config = dict(self.roi_config)
        fixture_value = inputs.get("fixture")
        if fixture_value is not None:
            if not isinstance(fixture_value, PipelineValue):
                raise PipelineTypeError(f"Node {self.id!r} fixture input must be a single wire")
            transform = fixture_value.data
            if not isinstance(transform, FixtureTransform):
                raise PipelineTypeError(f"Node {self.id!r} expected a fixture transform input")
            height, width = image_value.data.shape[:2]
            roi_config = transform_roi_config(
                roi_config, transform, width=width, height=height
            )
        return {"roi": PipelineValue("roi", roi_config)}


class RoiRectangleNode(_RoiDefinitionNode):
    def __init__(
        self,
        node_id: str,
        roi: NormRect | dict | None = None,
        name: str = "ROI Rectangle",
    ):
        super().__init__(node_id, "RoiRectangleNode", roi, name=name)


class RoiCircleNode(_RoiDefinitionNode):
    def __init__(
        self,
        node_id: str,
        roi: dict | None = None,
        name: str = "ROI Circle",
    ):
        super().__init__(node_id, "RoiCircleNode", roi, name=name)


class RoiFreehandNode(_RoiDefinitionNode):
    def __init__(
        self,
        node_id: str,
        roi: dict | None = None,
        name: str = "ROI Free-hand",
    ):
        super().__init__(node_id, "RoiFreehandNode", roi, name=name)


class RoiCombineNode(Node):
    def __init__(
        self,
        node_id: str,
        mode: str = "intersection",
        name: str = "ROI Combine",
    ):
        if mode not in {"union", "intersection"}:
            raise ValueError(f"Unsupported ROI combine mode: {mode!r}")
        super().__init__(
            node_id,
            name,
            {"roi_a": "roi", "roi_b": "roi"},
            {"roi": "roi"},
        )
        self.mode = mode

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        roi_a_value = inputs.get("roi_a")
        roi_b_value = inputs.get("roi_b")
        if roi_a_value is None or roi_b_value is None:
            raise PipelineTypeError(
                f"Node {self.id!r} needs both roi_a and roi_b inputs wired"
            )
        if isinstance(roi_a_value, list) or isinstance(roi_b_value, list):
            raise PipelineTypeError(f"Node {self.id!r} does not accept multi-wire ROI inputs")
        validate_value_kind(roi_a_value, "roi", node_id=self.id, port_name="roi_a")
        validate_value_kind(roi_b_value, "roi", node_id=self.id, port_name="roi_b")
        if not isinstance(roi_a_value.data, dict) or not isinstance(roi_b_value.data, dict):
            raise TypeError(f"Node {self.id!r} expected ROI config dict inputs")
        from core.roi import combine_roi_configs

        combined = combine_roi_configs(
            roi_a_value.data,
            roi_b_value.data,
            mode=self.mode,
        )
        return {"roi": PipelineValue("roi", combined)}


class ToolInferenceNode(Node):
    def __init__(
        self,
        node_id: str,
        loaded_tool: LoadedTool,
        name: str = "Tool Inference",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"score": "score", "heatmap": "heatmap"},
        )
        self.loaded_tool = loaded_tool

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        image_value = inputs["image"]
        if not isinstance(image_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} image input must be a single wire")
        crop = image_value.data
        if not isinstance(crop, np.ndarray):
            raise TypeError(f"Node {self.id!r} expected numpy image input")
        score, heatmap = self.loaded_tool.infer(crop)
        return {
            "score": PipelineValue("score", float(score)),
            "heatmap": PipelineValue("heatmap", normalize_map(heatmap)),
        }


class ThresholdVerdictNode(Node):
    def __init__(
        self,
        node_id: str,
        threshold: float,
        name: str = "Threshold Verdict",
    ):
        super().__init__(
            node_id,
            name,
            {"score": "score", "threshold": "threshold"},
            {"verdict": "verdict"},
        )
        self.threshold = threshold

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        score_value = inputs["score"]
        threshold_value = inputs["threshold"]
        if not isinstance(score_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} score input must be a single wire")
        if not isinstance(threshold_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} threshold input must be a single wire")
        score = float(score_value.data)
        threshold = float(threshold_value.data)
        passed = verdict_passed(score, threshold)
        return {"verdict": PipelineValue("verdict", passed)}


class ToleranceVerdictNode(Node):
    """Pass when measured value is inside a symmetric nominal tolerance band."""

    def __init__(
        self,
        node_id: str,
        nominal: float,
        tolerance: float,
        name: str = "Tolerance Verdict",
    ):
        super().__init__(
            node_id,
            name,
            {"score": "score"},
            {"verdict": "verdict"},
        )
        self.nominal = nominal
        self.tolerance = tolerance

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        score_value = inputs["score"]
        if not isinstance(score_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} score input must be a single wire")
        value = float(score_value.data)
        passed = measurement_in_tolerance(value, float(self.nominal), float(self.tolerance))
        return {"verdict": PipelineValue("verdict", passed)}


class CountVerdictNode(Node):
    """Pass when an input count matches an expected quantity / presence spec."""

    def __init__(
        self,
        node_id: str,
        expected: int = 1,
        mode: str = "min",
        max_expected: int = 1,
        name: str = "Count Verdict",
    ):
        if mode not in {"exact", "min", "range"}:
            raise ValueError(f"Unsupported count verdict mode: {mode!r}")
        super().__init__(
            node_id,
            name,
            {"count": "count"},
            {"verdict": "verdict"},
        )
        self.expected = int(expected)
        self.mode = mode
        self.max_expected = int(max_expected)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        count_value = inputs["count"]
        if not isinstance(count_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} count input must be a single wire")
        count = int(count_value.data)
        passed = count_in_spec(count, self.mode, self.expected, self.max_expected)
        return {"verdict": PipelineValue("verdict", passed)}


class CombineNode(Node):
    # Legacy "any_defect" framing ("defect if any input is a defect") is logically
    # identical to "all_pass", so old documents migrate to all_pass on load.
    _MODE_ALIASES = {"any_defect": "all_pass"}
    COMBINE_MODES = ("all_pass", "any_pass")

    def __init__(
        self,
        node_id: str,
        mode: str = "all_pass",
        name: str = "Combine Verdicts",
    ):
        mode = self._MODE_ALIASES.get(mode, mode)
        if mode not in self.COMBINE_MODES:
            raise ValueError(f"Unsupported combine mode: {mode!r}")
        super().__init__(
            node_id,
            name,
            {"verdict_a": "verdict", "verdict_b": "verdict"},
            {"verdict": "verdict"},
        )
        self.mode = mode

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        verdict_values: list[PipelineValue] = []
        for port_name in self.input_ports:
            if port_name not in inputs:
                continue
            item = inputs[port_name]
            values = item if isinstance(item, list) else [item]
            for value in values:
                validate_value_kind(value, "verdict", node_id=self.id, port_name=port_name)
                verdict_values.append(value)
        if not verdict_values:
            raise PipelineTypeError(
                f"Node {self.id!r} needs at least one verdict input on "
                f"verdict_a or verdict_b"
            )
        passed_flags = [bool(item.data) for item in verdict_values]
        # all_pass → PASS only when every input passes (AND).
        # any_pass → PASS when at least one input passes (OR).
        combined = any(passed_flags) if self.mode == "any_pass" else all(passed_flags)
        return {"verdict": PipelineValue("verdict", combined)}


class ConstantThresholdNode(Node):
    """Helper source for a fixed threshold value."""

    def __init__(self, node_id: str, threshold: float, name: str = "Threshold"):
        super().__init__(node_id, name, {}, {"threshold": "threshold"})
        self.threshold = threshold

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        return {"threshold": PipelineValue("threshold", float(self.threshold))}


class CalibrationConstantNode(Node):
    """Source node emitting a pixel→mm calibration (mm per pixel)."""

    def __init__(self, node_id: str, mm_per_px: float = 1.0, name: str = "Calibration"):
        super().__init__(node_id, name, {}, {"calibration": "calibration"})
        self.mm_per_px = float(mm_per_px)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        return {"calibration": PipelineValue("calibration", Calibration(self.mm_per_px))}


class CalibrateMeasurementNode(Node):
    """Convert a measurement to millimetres using a wired calibration.

    Insert between a caliper node and a measurement output / tolerance check to
    work in mm. Without this node, measurements stay in pixels (the default).
    """

    def __init__(self, node_id: str, name: str = "Calibrate Measurement"):
        super().__init__(
            node_id,
            name,
            {"measurement": "measurement", "calibration": "calibration"},
            {"measurement": "measurement", "value": "score"},
        )

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        measurement_value = inputs["measurement"]
        calibration_value = inputs["calibration"]
        if not isinstance(measurement_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} measurement input must be a single wire")
        if not isinstance(calibration_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} calibration input must be a single wire")
        measurement = measurement_value.data
        calibration = calibration_value.data
        if not isinstance(measurement, Measurement):
            raise TypeError(f"Node {self.id!r} expected Measurement on measurement port")
        if not isinstance(calibration, Calibration):
            raise TypeError(f"Node {self.id!r} expected Calibration on calibration port")
        converted = calibrate_measurement(measurement, calibration)
        return {
            "measurement": PipelineValue("measurement", converted),
            "value": PipelineValue("score", float(converted.value)),
        }


class ScoreOutputNode(Node):
    """Display / tap node for a score value (passthrough)."""

    def __init__(self, node_id: str, name: str = "Score Output"):
        super().__init__(node_id, name, {"score": "score"}, {"score": "score"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        score_value = inputs["score"]
        if not isinstance(score_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} score input must be a single wire")
        return {"score": PipelineValue("score", float(score_value.data))}


class HeatmapOutputNode(Node):
    """Display / tap node for a heatmap (passthrough)."""

    def __init__(self, node_id: str, name: str = "Heatmap Output"):
        super().__init__(node_id, name, {"heatmap": "heatmap"}, {"heatmap": "heatmap"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        heatmap_value = inputs["heatmap"]
        if not isinstance(heatmap_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} heatmap input must be a single wire")
        return {"heatmap": PipelineValue("heatmap", heatmap_value.data)}


class BlobOverlayOutputNode(Node):
    """Display / tap node for a blob list (passthrough)."""

    def __init__(self, node_id: str, name: str = "Blob Output"):
        super().__init__(node_id, name, {"blob_list": "blob_list"}, {"blob_list": "blob_list"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        blob_value = inputs["blob_list"]
        if not isinstance(blob_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} blob_list input must be a single wire")
        blobs = blob_value.data
        if not isinstance(blobs, list):
            raise TypeError(f"Node {self.id!r} expected list blob_list input")
        for index, item in enumerate(blobs):
            if not isinstance(item, BlobInfo):
                raise TypeError(
                    f"Node {self.id!r} expected BlobInfo at blob_list[{index}], "
                    f"got {type(item).__name__}"
                )
        return {"blob_list": PipelineValue("blob_list", blobs)}


class CaliperMeasurementOutputNode(Node):
    """Display / tap node for measurement payloads (passthrough)."""

    def __init__(self, node_id: str, name: str = "Measurement Output"):
        super().__init__(
            node_id,
            name,
            {"measurement": "measurement"},
            {"measurement": "measurement"},
        )

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        measurement_value = inputs["measurement"]
        if not isinstance(measurement_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} measurement input must be a single wire")
        payload = measurement_value.data
        if payload is not None and not isinstance(payload, Measurement):
            raise TypeError(f"Node {self.id!r} expected Measurement input")
        return {"measurement": PipelineValue("measurement", payload)}


class PoseOutputNode(Node):
    """Log / tap node for a template-match pose (passthrough)."""

    def __init__(self, node_id: str, name: str = "Output Pose"):
        super().__init__(node_id, name, {"pose": "pose"}, {"pose": "pose"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        pose_value = inputs["pose"]
        if not isinstance(pose_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} pose input must be a single wire")
        return {"pose": PipelineValue("pose", pose_value.data)}


class DisplayOutputNode(Node):
    """Generic display / tap node: accepts a value of any kind and passes it through.

    Its single ``value`` port is wildcard-typed (``"any"``), so it can be wired to
    any node output. The result panel renders it by delegating to whatever feeds it
    (see ``ui.viewmodels.pipeline_result``), so it shows the upstream result no
    matter the payload type.
    """

    def __init__(self, node_id: str, name: str = "Display Output"):
        super().__init__(node_id, name, {"value": "any"}, {"value": "any"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        value = inputs["value"]
        # Multiple wires into a single display port: keep the first for passthrough.
        if isinstance(value, list):
            value = value[0]
        if not isinstance(value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} value input must be a wire")
        return {"value": value}


class BlobDetectNode(Node):
    """Detect connected components in a full image or ROI crop."""

    def __init__(
        self,
        node_id: str,
        *,
        threshold_mode: str = "binary",
        threshold_value: float = 127.0,
        connectivity: int = 8,
        min_area: int = 1,
        max_area: int = 10_000_000,
        name: str = "Blob Detect",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"blob_list": "blob_list", "count": "count"},
        )
        self.threshold_mode = threshold_mode
        self.threshold_value = threshold_value
        self.connectivity = connectivity
        self.min_area = min_area
        self.max_area = max_area

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        blobs = detect_blobs(
            bgr,
            threshold_mode=self.threshold_mode,
            threshold_value=self.threshold_value,
            connectivity=self.connectivity,
            min_area=self.min_area,
            max_area=self.max_area,
        )
        return {
            "blob_list": PipelineValue("blob_list", blobs),
            "count": PipelineValue("count", len(blobs)),
        }


class TextReadNode(Node):
    """Read text / barcodes from an image (OCR / barcode, optional backends)."""

    def __init__(
        self,
        node_id: str,
        *,
        mode: str = "auto",
        reader=None,
        name: str = "Text Read",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"text_list": "text_list", "count": "count"},
        )
        if mode not in {"auto", "barcode", "qrcode", "ocr"}:
            raise ValueError(f"Unsupported text mode: {mode!r}")
        self.mode = mode
        # Optional injected reader(bgr, mode=...) -> list[TextResult]; tests use this
        # to exercise the node without a real OCR/barcode backend installed.
        self._reader = reader

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        if self._reader is not None:
            results = list(self._reader(bgr, mode=self.mode))
        else:
            results = read_text(bgr, mode=self.mode)
        return {
            "text_list": PipelineValue("text_list", results),
            "count": PipelineValue("count", len(results)),
        }


class TextMatchVerdictNode(Node):
    """Pass/defect based on a regex applied to recovered text."""

    def __init__(
        self,
        node_id: str,
        *,
        pattern: str = "",
        match_mode: str = "any",
        name: str = "Text Match Verdict",
    ):
        super().__init__(
            node_id,
            name,
            {"text_list": "text_list"},
            {"verdict": "verdict"},
        )
        if match_mode not in {"any", "all", "none"}:
            raise ValueError(f"Unsupported text match mode: {match_mode!r}")
        self.pattern = pattern
        self.match_mode = match_mode

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        text_value = inputs["text_list"]
        if not isinstance(text_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} text_list input must be a single wire")
        results = list(text_value.data or [])
        passed = text_matches(results, self.pattern, match_mode=self.match_mode)
        return {"verdict": PipelineValue("verdict", passed)}


class TextOutputNode(Node):
    """Display / tap node for recovered text results (passthrough)."""

    def __init__(self, node_id: str, name: str = "Text Output"):
        super().__init__(node_id, name, {"text_list": "text_list"}, {"text_list": "text_list"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        text_value = inputs["text_list"]
        if not isinstance(text_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} text_list input must be a single wire")
        return {"text_list": PipelineValue("text_list", text_value.data)}


class BlurNode(Node):
    """Smooth an image (Gaussian / median)."""

    def __init__(self, node_id: str, *, method: str = "gaussian", ksize: int = 3, name: str = "Blur"):
        super().__init__(node_id, name, {"image": "image"}, {"image": "image"})
        self.method = method
        self.ksize = int(ksize)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        return {"image": PipelineValue("image", blur(bgr, method=self.method, ksize=self.ksize))}


class MorphologyNode(Node):
    """Morphological erode / dilate / open / close."""

    def __init__(self, node_id: str, *, op: str = "open", ksize: int = 3, iterations: int = 1, name: str = "Morphology"):
        super().__init__(node_id, name, {"image": "image"}, {"image": "image"})
        self.op = op
        self.ksize = int(ksize)
        self.iterations = int(iterations)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        return {"image": PipelineValue("image", morphology(bgr, op=self.op, ksize=self.ksize, iterations=self.iterations))}


class ThresholdImageNode(Node):
    """Binarize an image (binary / inverse / Otsu / adaptive)."""

    def __init__(self, node_id: str, *, method: str = "binary", thresh: float = 127.0,
                 maxval: float = 255.0, block_size: int = 11, c: float = 2.0, name: str = "Threshold Image"):
        super().__init__(node_id, name, {"image": "image"}, {"image": "image"})
        self.method = method
        self.thresh = float(thresh)
        self.maxval = float(maxval)
        self.block_size = int(block_size)
        self.c = float(c)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        out = threshold_image(
            bgr, method=self.method, thresh=self.thresh,
            maxval=self.maxval, block_size=self.block_size, c=self.c,
        )
        return {"image": PipelineValue("image", out)}


class ContrastNode(Node):
    """Brightness / contrast / gamma / CLAHE normalization."""

    def __init__(self, node_id: str, *, mode: str = "linear", alpha: float = 1.0, beta: float = 0.0,
                 gamma: float = 1.0, clip_limit: float = 2.0, tile: int = 8, name: str = "Contrast"):
        super().__init__(node_id, name, {"image": "image"}, {"image": "image"})
        self.mode = mode
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.clip_limit = float(clip_limit)
        self.tile = int(tile)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        out = adjust_contrast(
            bgr, mode=self.mode, alpha=self.alpha, beta=self.beta,
            gamma=self.gamma, clip_limit=self.clip_limit, tile=self.tile,
        )
        return {"image": PipelineValue("image", out)}


def _hsv_kwargs(node) -> dict:
    return dict(
        h_low=int(node.h_low), s_low=int(node.s_low), v_low=int(node.v_low),
        h_high=int(node.h_high), s_high=int(node.s_high), v_high=int(node.v_high),
    )


class ColorThresholdNode(Node):
    """Segment by HSV color band → mask image."""

    def __init__(self, node_id: str, *, h_low: int = 0, s_low: int = 0, v_low: int = 0,
                 h_high: int = 179, s_high: int = 255, v_high: int = 255, name: str = "Color Threshold"):
        super().__init__(node_id, name, {"image": "image"}, {"image": "image"})
        self.h_low, self.s_low, self.v_low = int(h_low), int(s_low), int(v_low)
        self.h_high, self.s_high, self.v_high = int(h_high), int(s_high), int(v_high)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        mask = color_mask(bgr, **_hsv_kwargs(self))
        return {"image": PipelineValue("image", mask_to_bgr(mask))}


class ColorPresenceNode(Node):
    """Fraction of the image matching an HSV band → score (+ mask image)."""

    def __init__(self, node_id: str, *, h_low: int = 0, s_low: int = 0, v_low: int = 0,
                 h_high: int = 179, s_high: int = 255, v_high: int = 255, name: str = "Color Presence"):
        super().__init__(node_id, name, {"image": "image"}, {"score": "score", "image": "image"})
        self.h_low, self.s_low, self.v_low = int(h_low), int(s_low), int(v_low)
        self.h_high, self.s_high, self.v_high = int(h_high), int(s_high), int(v_high)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        mask = color_mask(bgr, **_hsv_kwargs(self))
        return {
            "score": PipelineValue("score", color_fraction(mask)),
            "image": PipelineValue("image", mask_to_bgr(mask)),
        }


class CircleFitNode(Node):
    """Fit the dominant circle (Hough) → diameter measurement."""

    def __init__(self, node_id: str, *, dp: float = 1.2, min_dist_frac: float = 0.25,
                 param1: float = 100.0, param2: float = 30.0, min_radius_frac: float = 0.05,
                 max_radius_frac: float = 0.5, name: str = "Circle Fit"):
        super().__init__(node_id, name, {"image": "image"}, {"measurement": "measurement", "value": "score"})
        self.dp = float(dp)
        self.min_dist_frac = float(min_dist_frac)
        self.param1 = float(param1)
        self.param2 = float(param2)
        self.min_radius_frac = float(min_radius_frac)
        self.max_radius_frac = float(max_radius_frac)

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        measurement = fit_circle(
            bgr, dp=self.dp, min_dist_frac=self.min_dist_frac, param1=self.param1,
            param2=self.param2, min_radius_frac=self.min_radius_frac, max_radius_frac=self.max_radius_frac,
        )
        if measurement is None:
            return {
                "measurement": PipelineValue("measurement", None),
                "value": PipelineValue("score", float("nan")),
            }
        return {
            "measurement": PipelineValue("measurement", measurement),
            "value": PipelineValue("score", float(measurement.value)),
        }


class MathNode(Node):
    """Combine two scalar scores with an arithmetic op → score."""

    _OPS = ("add", "subtract", "multiply", "divide", "min", "max")

    def __init__(self, node_id: str, *, op: str = "add", name: str = "Math"):
        if op not in self._OPS:
            raise ValueError(f"Unsupported math op: {op!r}")
        super().__init__(node_id, name, {"a": "score", "b": "score"}, {"score": "score"})
        self.op = op

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        a_val = inputs["a"]
        b_val = inputs["b"]
        if not isinstance(a_val, PipelineValue) or not isinstance(b_val, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} a and b inputs must be single wires")
        a = float(a_val.data)
        b = float(b_val.data)
        if self.op == "add":
            result = a + b
        elif self.op == "subtract":
            result = a - b
        elif self.op == "multiply":
            result = a * b
        elif self.op == "divide":
            result = a / b if b != 0 else float("nan")
        elif self.op == "min":
            result = min(a, b)
        else:
            result = max(a, b)
        return {"score": PipelineValue("score", float(result))}


class FixtureNode(Node):
    """Turn a located pose into a transform that repositions reference-frame ROIs.

    Wire a ``pose`` in (Template Match or Object Detect) and capture a reference. The
    node emits a ``fixture`` transform; a downstream ROI wired to it follows the part,
    while the image itself is never warped.
    """

    def __init__(self, node_id: str, *, ref_x: float = 0.5, ref_y: float = 0.5,
                 ref_angle_deg: float = 0.0, correct_rotation: bool = True, name: str = "Fixture"):
        super().__init__(node_id, name, {"pose": "pose"}, {"fixture": "fixture"})
        self.ref_x = float(ref_x)
        self.ref_y = float(ref_y)
        self.ref_angle_deg = float(ref_angle_deg)
        self.correct_rotation = bool(correct_rotation)

    def run(self, inputs):
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        pose_value = inputs["pose"]
        if not isinstance(pose_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} pose input must be a single wire")
        pose = pose_value.data
        if not isinstance(pose, Pose):
            raise PipelineTypeError(f"Node {self.id!r} expected a pose input")
        reference = FixtureReference(self.ref_x, self.ref_y, self.ref_angle_deg)
        transform = fixture_transform(pose, reference, correct_rotation=self.correct_rotation)
        return {"fixture": PipelineValue("fixture", transform)}


class CaliperDistanceNode(Node):
    """Measure pixel distance between two profile edges in an image or ROI crop."""

    def __init__(
        self,
        node_id: str,
        *,
        x1: float = 0.1,
        y1: float = 0.5,
        x2: float = 0.9,
        y2: float = 0.5,
        band_width: int = 3,
        edge_select: str = "outer",
        polarity: str = "any",
        min_strength: float = 10.0,
        name: str = "Caliper Distance",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"measurement": "measurement", "value": "score"},
        )
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.band_width = band_width
        self.edge_select = edge_select
        self.polarity = polarity
        self.min_strength = min_strength

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        height, width = bgr.shape[:2]
        scan_line = ScanLine(
            start=(float(self.x1) * max(width - 1, 1), float(self.y1) * max(height - 1, 1)),
            end=(float(self.x2) * max(width - 1, 1), float(self.y2) * max(height - 1, 1)),
            band_width=max(1, int(self.band_width)),
        )
        measurement = measure_distance(
            bgr,
            scan_line=scan_line,
            edge_select=self.edge_select,
            polarity=self.polarity,
            min_strength=float(self.min_strength),
        )
        if measurement is None:
            return {
                "measurement": PipelineValue("measurement", None),
                "value": PipelineValue("score", float("nan")),
            }
        return {
            "measurement": PipelineValue("measurement", measurement),
            "value": PipelineValue("score", float(measurement.value)),
        }


class CaliperAngleNode(Node):
    """Measure angle between two fitted lines or one line and a reference angle."""

    def __init__(
        self,
        node_id: str,
        *,
        x1: float = 0.1,
        y1: float = 0.2,
        x2: float = 0.9,
        y2: float = 0.2,
        mode: str = "two_line",
        r2_x1: float = 0.2,
        r2_y1: float = 0.8,
        r2_x2: float = 0.8,
        r2_y2: float = 0.2,
        reference_angle_deg: float = 0.0,
        angle_convention: str = "acute",
        band_width: int = 7,
        min_edge_points: int = 20,
        name: str = "Caliper Angle",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"measurement": "measurement", "value": "score"},
        )
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.mode = mode
        self.r2_x1 = r2_x1
        self.r2_y1 = r2_y1
        self.r2_x2 = r2_x2
        self.r2_y2 = r2_y2
        self.reference_angle_deg = reference_angle_deg
        self.angle_convention = angle_convention
        self.band_width = band_width
        self.min_edge_points = min_edge_points

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        from core.caliper import fit_line_in_region

        bgr = _resolve_image_input(self.id, inputs)
        height, width = bgr.shape[:2]
        width_scale = max(width - 1, 1)
        height_scale = max(height - 1, 1)
        region1 = ScanLine(
            start=(float(self.x1) * width_scale, float(self.y1) * height_scale),
            end=(float(self.x2) * width_scale, float(self.y2) * height_scale),
            band_width=max(1, int(self.band_width)),
        )

        def line_fitter(bgr_image: np.ndarray, scan_line: ScanLine):
            return fit_line_in_region(
                bgr_image,
                scan_line,
                min_edge_points=int(self.min_edge_points),
            )

        if str(self.mode) == "reference":
            region2_or_reference: ScanLine | float = float(self.reference_angle_deg)
        else:
            region2_or_reference = ScanLine(
                start=(
                    float(self.r2_x1) * width_scale,
                    float(self.r2_y1) * height_scale,
                ),
                end=(
                    float(self.r2_x2) * width_scale,
                    float(self.r2_y2) * height_scale,
                ),
                band_width=max(1, int(self.band_width)),
            )

        measurement = measure_angle(
            bgr,
            region1=region1,
            region2_or_reference=region2_or_reference,
            angle_convention=self.angle_convention,
            line_fitter=line_fitter,
        )
        if measurement is None:
            return {
                "measurement": PipelineValue("measurement", None),
                "value": PipelineValue("score", float("nan")),
            }
        return {
            "measurement": PipelineValue("measurement", measurement),
            "value": PipelineValue("score", float(measurement.value)),
        }


class CaliperPositionNode(Node):
    """Measure one profile edge position along a scan line in an image or ROI crop."""

    def __init__(
        self,
        node_id: str,
        *,
        x1: float = 0.1,
        y1: float = 0.5,
        x2: float = 0.9,
        y2: float = 0.5,
        band_width: int = 3,
        edge_select: str = "first",
        polarity: str = "any",
        min_strength: float = 10.0,
        name: str = "Caliper Position",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"measurement": "measurement", "value": "score"},
        )
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.band_width = band_width
        self.edge_select = edge_select
        self.polarity = polarity
        self.min_strength = min_strength

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        height, width = bgr.shape[:2]
        scan_line = ScanLine(
            start=(float(self.x1) * max(width - 1, 1), float(self.y1) * max(height - 1, 1)),
            end=(float(self.x2) * max(width - 1, 1), float(self.y2) * max(height - 1, 1)),
            band_width=max(1, int(self.band_width)),
        )
        measurement = measure_position(
            bgr,
            scan_line=scan_line,
            edge_select=self.edge_select,
            polarity=self.polarity,
            min_strength=float(self.min_strength),
        )
        if measurement is None:
            return {
                "measurement": PipelineValue("measurement", None),
                "value": PipelineValue("score", float("nan")),
            }
        return {
            "measurement": PipelineValue("measurement", measurement),
            "value": PipelineValue("score", float(measurement.value)),
        }


class BlobFilterNode(Node):
    """Filter blobs by area and circularity."""

    def __init__(
        self,
        node_id: str,
        *,
        min_area: int = 0,
        max_area: int = 10_000_000,
        min_circularity: float = 0.0,
        max_circularity: float = 1.0,
        name: str = "Blob Filter",
    ):
        super().__init__(
            node_id,
            name,
            {"blob_list": "blob_list"},
            {"blob_list": "blob_list", "count": "count"},
        )
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
        self.max_circularity = max_circularity

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        blob_value = inputs["blob_list"]
        if not isinstance(blob_value, PipelineValue):
            raise PipelineTypeError(f"Node {self.id!r} blob_list input must be a single wire")
        source = blob_value.data
        if not isinstance(source, list):
            raise TypeError(f"Node {self.id!r} expected list blob_list input")
        for index, item in enumerate(source):
            if not isinstance(item, BlobInfo):
                raise TypeError(
                    f"Node {self.id!r} expected BlobInfo at blob_list[{index}], "
                    f"got {type(item).__name__}"
                )
        filtered = filter_blobs(
            source,
            min_area=self.min_area,
            max_area=self.max_area,
            min_circularity=self.min_circularity,
            max_circularity=self.max_circularity,
        )
        return {
            "blob_list": PipelineValue("blob_list", filtered),
            "count": PipelineValue("count", len(filtered)),
        }


class TemplateMatchNode(Node):
    """Match a prepared template against a full image or ROI crop."""

    def __init__(
        self,
        node_id: str,
        *,
        artifact: TemplateArtifact,
        template_path: str = "",
        template_image_b64: str = "",
        detector: str = "orb",
        orb_params: OrbDetectorParams | None = None,
        ratio_threshold: float = 0.75,
        min_inliers: int = 4,
        max_matches: int = 10,
        name: str = "Template Match",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"match_list": "match_list", "count": "count", "pose": "pose"},
        )
        self.artifact = artifact
        self.template_path = template_path
        self.template_image_b64 = template_image_b64
        self.detector = detector
        self.orb_params = orb_params
        self.ratio_threshold = ratio_threshold
        self.min_inliers = min_inliers
        self.max_matches = max_matches

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        matches = match_template(
            bgr,
            self.artifact,
            ratio_threshold=self.ratio_threshold,
            min_inliers=self.min_inliers,
            max_matches=self.max_matches,
        )
        pose = best_pose(matches)
        return {
            "match_list": PipelineValue("match_list", matches),
            "count": PipelineValue("count", len(matches)),
            "pose": PipelineValue("pose", pose),
        }


def _pose_from_detections(detections: list, shape) -> Pose | None:
    """Pose of the strongest detection (normalized centre + OBB heading), or None.

    Lets an Object Detect node drive a Fixture: the highest-confidence object's
    centre and angle become the located pose. Angle is 0 for plain detect models
    (no orientation); OBB models supply a real heading.
    """
    if not detections:
        return None
    best = max(detections, key=lambda d: d.confidence)
    height, width = shape[:2]
    if width <= 0 or height <= 0:
        return None
    angle = best.angle_deg if best.angle_deg is not None else 0.0
    return Pose(
        centroid_norm=(best.cx / float(width), best.cy / float(height)),
        angle_deg=float(angle),
        scale=1.0,
    )


class ObjectDetectNode(Node):
    """Run a trained object-detection model on a full image or ROI crop."""

    def __init__(
        self,
        node_id: str,
        *,
        detector: object,
        preset: str = "",
        confidence: float = 0.25,
        max_detections: int = 100,
        class_allowlist: list[int] | None = None,
        name: str = "Object Detect",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"detection_list": "detection_list", "count": "count", "pose": "pose"},
        )
        self.detector = detector
        self.preset = preset
        self.confidence = confidence
        self.max_detections = max_detections
        self.class_allowlist = list(class_allowlist or [])

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        detections = self.detector.detect(bgr)
        if not isinstance(detections, list):
            raise TypeError(f"Node {self.id!r} detector returned non-list detections")
        return {
            "detection_list": PipelineValue("detection_list", detections),
            "count": PipelineValue("count", len(detections)),
            "pose": PipelineValue("pose", _pose_from_detections(detections, bgr.shape)),
        }


class ImageClassifyNode(Node):
    """Classify a whole image with a trained YOLO-cls model → class label + score."""

    def __init__(
        self,
        node_id: str,
        *,
        classifier: object,
        preset: str = "",
        name: str = "Image Classify",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"score": "score", "label": "label"},
        )
        self.classifier = classifier
        self.preset = preset

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_input(self.id, inputs)
        label, confidence = self.classifier.classify(bgr)
        return {
            "score": PipelineValue("score", float(confidence)),
            "label": PipelineValue("label", str(label)),
        }


def _resolve_image_input(
    node_id: str,
    inputs: dict[str, PipelineValue | list[PipelineValue]],
) -> np.ndarray:
    """Extract and validate the 'image' port value for nodes that consume images.

    Accepts a single PipelineValue or the first element of a multi-wire list
    (the graph executor enforces that image ports only ever carry one wire).
    """
    image_value = inputs.get("image")
    if image_value is None:
        raise PipelineTypeError(f"Node {node_id!r} requires a wired image input")
    if isinstance(image_value, list):
        image_value = image_value[0]
    if not isinstance(image_value, PipelineValue):
        raise PipelineTypeError(f"Node {node_id!r} image input must be a PipelineValue")
    if image_value.kind != "image":
        raise PipelineTypeError(
            f"Node {node_id!r} expected image port, got {image_value.kind!r}"
        )
    bgr = image_value.data
    if not isinstance(bgr, np.ndarray):
        raise TypeError(f"Node {node_id!r} expected numpy array on image port")
    return bgr

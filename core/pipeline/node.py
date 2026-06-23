"""Built-in pipeline nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from core import (
    NormRect,
    crop_norm,
    measurement_in_tolerance,
    normalize_map,
    verdict_passed,
)
from core.caliper import Measurement, ScanLine, measure_angle, measure_distance, measure_position
from core.tools.base import LoadedTool
from core.blob_analysis import BlobInfo, detect_blobs, filter_blobs
from core.template_matching import (
    TemplateArtifact,
    best_pose,
    match as match_template,
    prepare_template,
    OrbDetectorParams,
)
from core.pipeline.types import PipelineTypeError, PipelineValue, validate_node_inputs


class Node(ABC):
    """Base class for pipeline graph nodes."""

    def __init__(
        self,
        node_id: str,
        name: str,
        input_ports: dict[str, str],
        output_ports: dict[str, str],
    ):
        self.id = node_id
        self.name = name
        self.input_ports = dict(input_ports)
        self.output_ports = dict(output_ports)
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


class CropRoiNode(Node):
    def __init__(
        self,
        node_id: str,
        roi: NormRect,
        name: str = "Crop ROI",
    ):
        super().__init__(
            node_id,
            name,
            {"image": "image"},
            {"roi_image": "roi_image"},
        )
        self.roi = roi

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        image_value = inputs["image"]
        assert isinstance(image_value, PipelineValue)
        bgr = image_value.data
        rect = self.roi
        if not isinstance(bgr, np.ndarray):
            raise TypeError(f"Node {self.id!r} expected numpy image input")
        if not isinstance(rect, NormRect):
            raise TypeError(f"Node {self.id!r} expected NormRect input")
        crop = crop_norm(bgr, rect)
        if crop is None:
            raise ValueError(f"Node {self.id!r} ROI crop too small or invalid")
        return {"roi_image": PipelineValue("roi_image", crop)}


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
            {"roi_image": "roi_image"},
            {"score": "score", "heatmap": "heatmap"},
        )
        self.loaded_tool = loaded_tool

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        roi_value = inputs["roi_image"]
        assert isinstance(roi_value, PipelineValue)
        crop = roi_value.data
        if not isinstance(crop, np.ndarray):
            raise TypeError(f"Node {self.id!r} expected numpy roi_image input")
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
        assert isinstance(score_value, PipelineValue)
        assert isinstance(threshold_value, PipelineValue)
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
        assert isinstance(score_value, PipelineValue)
        value = float(score_value.data)
        passed = measurement_in_tolerance(value, float(self.nominal), float(self.tolerance))
        return {"verdict": PipelineValue("verdict", passed)}


class CombineNode(Node):
    def __init__(
        self,
        node_id: str,
        mode: str = "any_defect",
        name: str = "Combine Verdicts",
    ):
        if mode not in {"any_defect", "all_pass"}:
            raise ValueError(f"Unsupported combine mode: {mode!r}")
        super().__init__(
            node_id,
            name,
            {"verdict": "verdict"},
            {"verdict": "verdict"},
        )
        self.mode = mode

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        raw = inputs["verdict"]
        values = raw if isinstance(raw, list) else [raw]
        passed_flags = [bool(item.data) for item in values]
        if not passed_flags:
            combined = False
        elif self.mode == "any_defect":
            combined = all(passed_flags)
        else:
            combined = all(passed_flags)
        return {"verdict": PipelineValue("verdict", combined)}


class ConstantThresholdNode(Node):
    """Helper source for a fixed threshold value."""

    def __init__(self, node_id: str, threshold: float, name: str = "Threshold"):
        super().__init__(node_id, name, {}, {"threshold": "threshold"})
        self.threshold = threshold

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        return {"threshold": PipelineValue("threshold", float(self.threshold))}



class ScoreOutputNode(Node):
    """Display / tap node for a score value (passthrough)."""

    def __init__(self, node_id: str, name: str = "Score Output"):
        super().__init__(node_id, name, {"score": "score"}, {"score": "score"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        score_value = inputs["score"]
        assert isinstance(score_value, PipelineValue)
        return {"score": PipelineValue("score", float(score_value.data))}


class HeatmapOutputNode(Node):
    """Display / tap node for a heatmap (passthrough)."""

    def __init__(self, node_id: str, name: str = "Heatmap Output"):
        super().__init__(node_id, name, {"heatmap": "heatmap"}, {"heatmap": "heatmap"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        heatmap_value = inputs["heatmap"]
        assert isinstance(heatmap_value, PipelineValue)
        return {"heatmap": PipelineValue("heatmap", heatmap_value.data)}


class BlobOverlayOutputNode(Node):
    """Display / tap node for a blob list (passthrough)."""

    def __init__(self, node_id: str, name: str = "Blob Output"):
        super().__init__(node_id, name, {"blob_list": "blob_list"}, {"blob_list": "blob_list"})

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        validate_node_inputs(inputs, self.input_ports, node_id=self.id)
        blob_value = inputs["blob_list"]
        assert isinstance(blob_value, PipelineValue)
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
        assert isinstance(measurement_value, PipelineValue)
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
        assert isinstance(pose_value, PipelineValue)
        return {"pose": PipelineValue("pose", pose_value.data)}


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
            {"image": "image", "roi_image": "roi_image"},
            {"blob_list": "blob_list", "count": "count"},
        )
        self.threshold_mode = threshold_mode
        self.threshold_value = threshold_value
        self.connectivity = connectivity
        self.min_area = min_area
        self.max_area = max_area

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_or_roi_input(self.id, inputs)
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
            {"image": "image", "roi_image": "roi_image"},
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
        bgr = _resolve_image_or_roi_input(self.id, inputs)
        height, width = bgr.shape[:2]
        scan_line = ScanLine(
            start=(float(self.x1) * max(width - 1, 1), float(self.y1) * max(height - 1, 1)),
            end=(float(self.x2) * max(width - 1, 1), float(self.y2) * max(height - 1, 1)),
            band_width=max(1, int(self.band_width)),
        )
        measurement = measure_distance(
            bgr,
            scan_line=scan_line,
            edge_select=str(self.edge_select),  # type: ignore[arg-type]
            polarity=str(self.polarity),  # type: ignore[arg-type]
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
            {"image": "image", "roi_image": "roi_image"},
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

        bgr = _resolve_image_or_roi_input(self.id, inputs)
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
            angle_convention=str(self.angle_convention),  # type: ignore[arg-type]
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
            {"image": "image", "roi_image": "roi_image"},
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
        bgr = _resolve_image_or_roi_input(self.id, inputs)
        height, width = bgr.shape[:2]
        scan_line = ScanLine(
            start=(float(self.x1) * max(width - 1, 1), float(self.y1) * max(height - 1, 1)),
            end=(float(self.x2) * max(width - 1, 1), float(self.y2) * max(height - 1, 1)),
            band_width=max(1, int(self.band_width)),
        )
        measurement = measure_position(
            bgr,
            scan_line=scan_line,
            edge_select=str(self.edge_select),  # type: ignore[arg-type]
            polarity=str(self.polarity),  # type: ignore[arg-type]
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
        assert isinstance(blob_value, PipelineValue)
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
            {"image": "image", "roi_image": "roi_image"},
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
        bgr = _resolve_image_or_roi_input(self.id, inputs)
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
            {"image": "image", "roi_image": "roi_image"},
            {"detection_list": "detection_list", "count": "count"},
        )
        self.detector = detector
        self.preset = preset
        self.confidence = confidence
        self.max_detections = max_detections
        self.class_allowlist = list(class_allowlist or [])

    def run(self, inputs: dict[str, PipelineValue | list[PipelineValue]]) -> dict[str, PipelineValue]:
        bgr = _resolve_image_or_roi_input(self.id, inputs)
        detections = self.detector.detect(bgr)
        if not isinstance(detections, list):
            raise TypeError(f"Node {self.id!r} detector returned non-list detections")
        return {
            "detection_list": PipelineValue("detection_list", detections),
            "count": PipelineValue("count", len(detections)),
        }


def _resolve_image_or_roi_input(
    node_id: str,
    inputs: dict[str, PipelineValue | list[PipelineValue]],
) -> np.ndarray:
    image_value = inputs.get("image")
    roi_value = inputs.get("roi_image")
    if image_value is not None and roi_value is not None:
        raise PipelineTypeError(
            f"Node {node_id!r} accepts only one of image or roi_image, not both"
        )
    chosen = image_value if image_value is not None else roi_value
    if chosen is None:
        raise PipelineTypeError(
            f"Node {node_id!r} requires a wired image or roi_image input"
        )
    if isinstance(chosen, list):
        chosen = chosen[0]
    assert isinstance(chosen, PipelineValue)
    if chosen.kind not in {"image", "roi_image"}:
        raise PipelineTypeError(
            f"Node {node_id!r} expected image or roi_image, got {chosen.kind!r}"
        )
    bgr = chosen.data
    if not isinstance(bgr, np.ndarray):
        raise TypeError(f"Node {node_id!r} expected numpy image input")
    return bgr

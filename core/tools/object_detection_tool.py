"""Object Detection tool adapter — YOLO model loaded once at load time."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from core.object_detection import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    Detection,
    detection_mask_from_bgr,
    run_detection,
    warn_class_name_mismatch,
)
from core.tools.visual_axis import refine_detection_heading_from_image

if TYPE_CHECKING:
    from core.tools.base import ToolLoadContext

log = logging.getLogger(__name__)

OBJECT_DETECTION_MODULE = "object_detection"
OBJECT_DETECTION_METHOD = "yolo"


@dataclass
class _YoloPredictor:
    """Thin wrapper so inference stays testable without importing ultralytics here.

    Holds a lock so that when a predictor is shared from the process-wide cache
    (see :func:`_load_yolo_predictor`), concurrent inference on the same YOLO model
    — which keeps prediction state on the model object — is serialized. Distinct
    models still run in parallel.
    """

    _model: Any
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __call__(self, bgr: np.ndarray) -> Any:
        with self._lock:
            return self._model.predict(
                bgr,
                verbose=False,
                device="cpu",
            )


@dataclass
class ObjectDetectionLoadedTool:
    """Cached YOLO model for repeated detection."""

    class_names: list[str]
    task: str
    confidence_threshold: float
    max_detections: int
    class_allowlist: list[int]
    image_size: int
    default_threshold: float | None
    _predictor: _YoloPredictor

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        detections = run_detection(
            self._predictor,
            image_bgr,
            class_names=self.class_names,
            confidence_threshold=self.confidence_threshold,
            max_detections=self.max_detections,
            class_allowlist=self.class_allowlist or None,
            task=self.task,
        )
        if self.task == "obb":
            detections = [
                refine_detection_heading_from_image(image_bgr, item)
                for item in detections
            ]
        return detections

    def classify(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Top-1 (class_name, confidence) for a classify-task model."""
        from core.object_detection import classify_from_ultralytics_results

        results = self._predictor(image_bgr)
        return classify_from_ultralytics_results(results, class_names=self.class_names)

    def infer(self, roi_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        if self.task == "classify":
            _name, confidence = self.classify(roi_bgr)
            return float(confidence), np.zeros(roi_bgr.shape[:2], dtype=np.float32)
        detections = self.detect(roi_bgr)
        return float(len(detections)), detection_mask_from_bgr(roi_bgr, detections)


class ObjectDetectionTool:
    name = "ObjectDetection"

    def list_presets(self) -> list[str]:
        from core.models.presets import list_detection_model_presets

        return list_detection_model_presets()

    def load(self, ctx: ToolLoadContext) -> ObjectDetectionLoadedTool:
        if not ctx.preset:
            raise ValueError(
                "ObjectDetection requires ToolLoadContext.preset (manifest model id)."
            )
        from core.models.presets import resolve_record_for_preset

        record = resolve_record_for_preset(ctx.preset)
        if record is None:
            raise FileNotFoundError(
                f"No trained model for preset {ctx.preset!r}. "
                "Train a model in the Models tab first."
            )
        if record.category != OBJECT_DETECTION_MODULE:
            raise ValueError(
                f"Preset {ctx.preset!r} is not an object-detection model "
                f"(category={record.category!r})."
            )

        weights_path = os.fspath(record.weights_path)
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f"Weights file missing for model {record.name!r}: {weights_path}"
            )

        config = dict(ctx.config or {})
        confidence = float(
            config.get("confidence", record.threshold or DEFAULT_CONFIDENCE_THRESHOLD)
        )
        max_detections = int(config.get("max_detections", 100))
        allowlist_raw = config.get("class_allowlist", [])
        class_allowlist = [int(value) for value in allowlist_raw] if allowlist_raw else []
        class_names = _resolve_class_names(record)
        task = _resolve_task(record)

        prev_device = os.environ.get("YOLO_DEVICE")
        os.environ["YOLO_DEVICE"] = "cpu"
        try:
            predictor, model_names = _load_yolo_predictor(weights_path)
        finally:
            if prev_device is None:
                os.environ.pop("YOLO_DEVICE", None)
            else:
                os.environ["YOLO_DEVICE"] = prev_device

        warn_class_name_mismatch(class_names, model_names, preset=ctx.preset)

        log.info(
            "Loaded object-detection record=%s preset=%s task=%s weights=%s classes=%s",
            record.id,
            ctx.preset,
            task,
            weights_path,
            class_names,
        )
        return ObjectDetectionLoadedTool(
            class_names=class_names,
            task=task,
            confidence_threshold=confidence,
            max_detections=max_detections,
            class_allowlist=class_allowlist,
            image_size=int(record.params.get("img_size", 640)),
            default_threshold=record.threshold,
            _predictor=predictor,
        )


def _resolve_class_names(record) -> list[str]:
    if record.classes:
        return [str(name) for name in record.classes]
    metrics_classes = record.metrics.get("classes")
    if isinstance(metrics_classes, list) and metrics_classes:
        return [str(name) for name in metrics_classes]
    params_classes = record.params.get("classes")
    if isinstance(params_classes, list) and params_classes:
        return [str(name) for name in params_classes]
    return []


def _resolve_task(record) -> str:
    task = str(getattr(record, "task", "") or record.params.get("task") or record.metrics.get("task") or "detect")
    if task not in ("detect", "obb", "segment", "classify"):
        return "detect"
    return task


def _model_names_from_yolo(model: Any) -> list[str]:
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        ordered_keys = sorted(names.keys(), key=lambda key: int(key) if str(key).isdigit() else str(key))
        return [str(names[key]) for key in ordered_keys]
    if isinstance(names, (list, tuple)):
        return [str(name) for name in names]
    return []


# Process-wide cache of loaded YOLO predictors, keyed by the weights file's
# identity (abs path + mtime + size). The runtime graph is rebuilt every run, so
# without this the model was reconstructed on each run; caching lets repeat runs
# and the startup warm reuse one in-memory model. An mtime/size change (retrained
# file at the same path) invalidates the entry automatically.
_predictor_cache: dict[tuple[str, int, int], tuple[_YoloPredictor, list[str]]] = {}
_predictor_cache_lock = threading.Lock()


def _weights_cache_key(weights_path: str) -> tuple[str, int, int] | None:
    try:
        stat = os.stat(weights_path)
    except OSError:
        return None
    return (os.path.abspath(weights_path), stat.st_mtime_ns, stat.st_size)


def clear_object_detection_model_cache() -> None:
    """Drop all cached YOLO predictors (call when the model registry changes)."""
    with _predictor_cache_lock:
        _predictor_cache.clear()


def _load_yolo_predictor(weights_path: str) -> tuple[_YoloPredictor, list[str]]:
    key = _weights_cache_key(weights_path)
    if key is not None:
        with _predictor_cache_lock:
            hit = _predictor_cache.get(key)
        if hit is not None:
            return hit
    result = _build_yolo_predictor(weights_path)
    if key is not None:
        with _predictor_cache_lock:
            _predictor_cache[key] = result
    return result


def _build_yolo_predictor(weights_path: str) -> tuple[_YoloPredictor, list[str]]:
    from core.tools.yolo_trainer import ultralytics_available

    if not ultralytics_available():
        raise ImportError(
            "Object detection inference requires ultralytics and torch. "
            "Install with: pip install ultralytics"
        )

    weights_file = Path(weights_path)
    if weights_file.is_file() and weights_file.read_bytes()[:18] == b"DUMMY_YOLO_WEIGHTS":
        raise ValueError(
            "This model was trained with the offline dummy trainer because ultralytics "
            "was not installed at training time. Install ultralytics and retrain the "
            "model: pip install ultralytics"
        )

    from ultralytics import YOLO

    model = YOLO(weights_path)
    return _YoloPredictor(_model=model), _model_names_from_yolo(model)

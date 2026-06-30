"""Tests for the YOLO segment + classify task additions (mocked Ultralytics)."""

from __future__ import annotations

import types

import numpy as np
import pytest

from core.object_detection import (
    classify_from_ultralytics_results,
    detections_from_ultralytics_results,
)
from core.tools.yolo_trainer import _default_model_weights, _normalize_od_task


class _Arr:
    def __init__(self, data):
        self._data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _Arr(xyxy)
        self.conf = _Arr(conf)
        self.cls = _Arr(cls)

    def __len__(self):
        return len(self.xyxy.numpy())


def test_task_normalization_accepts_new_tasks():
    for task in ("detect", "obb", "segment", "classify"):
        assert _normalize_od_task(task) == task
    with pytest.raises(ValueError):
        _normalize_od_task("bogus")


def test_default_weights_per_task():
    assert _default_model_weights("", task="detect") == "yolov8n.pt"
    assert _default_model_weights("", task="obb") == "yolo11n-obb.pt"
    assert _default_model_weights("", task="segment") == "yolo11n-seg.pt"
    assert _default_model_weights("", task="classify") == "yolo11n-cls.pt"
    # An explicit variant gets the right suffix appended.
    assert _default_model_weights("yolo11s", task="segment") == "yolo11s-seg.pt"


def test_segment_parse_attaches_mask_polygon():
    boxes = _Boxes([[10, 10, 50, 60]], [0.9], [0])
    masks = types.SimpleNamespace(
        xy=[np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 60.0], [10.0, 60.0]])]
    )
    result = types.SimpleNamespace(boxes=boxes, masks=masks, names={0: "scratch"})
    dets = detections_from_ultralytics_results(
        [result], class_names=["scratch"], image_shape=(100, 100),
        confidence_threshold=0.25, max_detections=10, task="segment",
    )
    assert len(dets) == 1
    assert dets[0].mask_polygon is not None
    assert len(dets[0].mask_polygon) == 4
    assert dets[0].class_name == "scratch"


def test_detect_parse_has_no_mask():
    boxes = _Boxes([[10, 10, 50, 60]], [0.9], [0])
    result = types.SimpleNamespace(boxes=boxes, names={0: "obj"})
    dets = detections_from_ultralytics_results(
        [result], class_names=["obj"], image_shape=(100, 100),
        confidence_threshold=0.25, max_detections=10, task="detect",
    )
    assert dets[0].mask_polygon is None


def test_classify_parse_returns_top_class():
    probs = types.SimpleNamespace(top1=1, top1conf=0.97)
    result = types.SimpleNamespace(probs=probs, names={0: "good", 1: "defect"})
    name, conf = classify_from_ultralytics_results([result], class_names=["good", "defect"])
    assert name == "defect"
    assert conf == pytest.approx(0.97)


def test_classify_parse_empty():
    assert classify_from_ultralytics_results([]) == ("", 0.0)
    assert classify_from_ultralytics_results(
        [types.SimpleNamespace(probs=None)]
    ) == ("", 0.0)

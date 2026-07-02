"""Tests for object detection module, trainer, inference, node, and tool."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from core.models.modules import (
    detection_backend_method,
    forgevision_method,
    is_trainable,
    list_trainable_module_ids,
    methods_for_module,
    module_label,
    normalize_record_fields,
)
from core.models.presets import format_model_preset, list_detection_model_presets
from core.models.records import ModelRecord, TrainConfig
from core.models.resolver import resolve_active_model
from core.models.store import ModelStore
from core.models.trainer_factory import _ModuleTrainer, create_trainer
from core.object_detection import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    Detection,
    detections_from_ultralytics_results,
    format_detection_rows,
    normalize_axis_angle_deg,
    run_detection,
    warn_class_name_mismatch,
)
from core.pipeline.executor import execute
from core.pipeline.graph import Edge, PipelineGraph
from core.pipeline.node import ObjectDetectNode, SourceImageNode
from core.pipeline.serialization import (
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
    document_from_dict,
    document_to_dict,
)
from core.tools.base import ToolLoadContext
from core.tools.object_detection_tool import (
    ObjectDetectionLoadedTool,
    ObjectDetectionTool,
)
from core.tools.yolo_trainer import (
    DummyDetectionTrainer,
    YoloTrainer,
    read_class_names_from_data_yaml,
    ultralytics_available,
)

ULTRALYTICS_INTEGRATION = ultralytics_available()


def _fake_boxes(rows: list[tuple[float, float, float, float, float, float]]):
    xyxy = np.array([[r[0], r[1], r[2], r[3]] for r in rows], dtype=np.float32)
    conf = np.array([r[4] for r in rows], dtype=np.float32)
    cls = np.array([r[5] for r in rows], dtype=np.float32)

    boxes = MagicMock()
    boxes.xyxy = MagicMock()
    boxes.xyxy.cpu.return_value.numpy.return_value = xyxy
    boxes.conf = MagicMock()
    boxes.conf.cpu.return_value.numpy.return_value = conf
    boxes.cls = MagicMock()
    boxes.cls.cpu.return_value.numpy.return_value = cls
    boxes.__len__ = lambda _self: len(rows)
    return boxes


def _fake_obb(rows: list[tuple[float, float, float, float, float, float, float]]):
    """Rows: cx, cy, w, h, rotation_rad, confidence, class_id."""
    import math

    xywhr = np.array([[r[0], r[1], r[2], r[3], r[4]] for r in rows], dtype=np.float32)
    conf = np.array([r[5] for r in rows], dtype=np.float32)
    cls = np.array([r[6] for r in rows], dtype=np.float32)
    corners = np.array(
        [
            cv2.boxPoints(
                (
                    (float(r[0]), float(r[1])),
                    (float(r[2]), float(r[3])),
                    math.degrees(float(r[4])),
                )
            )
            for r in rows
        ],
        dtype=np.float32,
    )

    obb = MagicMock()
    obb.xywhr = MagicMock()
    obb.xywhr.cpu.return_value.numpy.return_value = xywhr
    obb.xyxyxyxy = MagicMock()
    obb.xyxyxyxy.cpu.return_value.numpy.return_value = corners
    obb.conf = MagicMock()
    obb.conf.cpu.return_value.numpy.return_value = conf
    obb.cls = MagicMock()
    obb.cls.cpu.return_value.numpy.return_value = cls
    obb.__len__ = lambda _self: len(rows)
    return obb


def _sample_detection(**overrides) -> Detection:
    defaults = {
        "cx": 30.0,
        "cy": 40.0,
        "width_px": 40.0,
        "height_px": 40.0,
        "angle_deg": None,
        "confidence": 0.9,
        "class_id": 0,
        "class_name": "screw",
    }
    defaults.update(overrides)
    return Detection(**defaults)


def _record(
    weights_path: Path,
    *,
    record_id: str = "od-1",
    classes: list[str] | None = None,
) -> ModelRecord:
    return ModelRecord(
        id=record_id,
        name="OD_YOLO_Demo",
        method="yolo",
        category="object_detection",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=10,
        threshold=0.25,
        weights_path=str(weights_path),
        source_data_path="/datasets/demo",
        params={"img_size": 640},
        metrics={"mAP50": 0.5, "mAP50-95": 0.35},
        classes=classes or ["screw", "nut"],
        is_active=True,
    )


def test_object_detection_module_registry():
    assert "object_detection" in list_trainable_module_ids()
    assert module_label("object_detection") == "Object Detection"
    assert methods_for_module("object_detection") == ["yolo"]
    assert is_trainable("object_detection") is True
    module_id, method_id = normalize_record_fields(
        category="object_detection",
        method="yolo",
    )
    assert module_id == "object_detection"
    assert method_id == "yolo"
    assert detection_backend_method(module_id, method_id) == "yolo"


def test_forgevision_method_rejects_object_detection():
    with pytest.raises(ValueError, match="anomaly_detection"):
        forgevision_method("object_detection", "yolo")


def test_dummy_detection_trainer_registers_active_record(tmp_path: Path):
    dataset = tmp_path / "dataset"
    train_images = dataset / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")

    trainer = DummyDetectionTrainer(tmp_path / "models")
    config = TrainConfig(
        name="OD Demo",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={
            "model_id": "od-model-1",
            "dataset_path": str(dataset),
            "classes": ["screw", "nut"],
        },
    )
    progress_log: list[tuple[int, str]] = []
    result = trainer.train(config, lambda pct, msg: progress_log.append((pct, msg)))

    assert result.weights_path.endswith("best.pt")
    assert Path(result.weights_path).is_file()
    assert result.suggested_threshold == pytest.approx(DEFAULT_CONFIDENCE_THRESHOLD)
    assert result.metrics["mAP50"] == pytest.approx(0.5)
    assert result.metrics["classes"] == ["screw", "nut"]
    assert progress_log[-1][0] == 100

    record = ModelRecord(
        id="od-model-1",
        name=config.name,
        method="yolo",
        category="object_detection",
        created_at=datetime.now(timezone.utc),
        num_train_images=result.num_images,
        threshold=result.suggested_threshold,
        weights_path=result.weights_path,
        source_data_path=str(dataset),
        params=dict(config.params),
        metrics=dict(result.metrics),
        classes=["screw", "nut"],
        is_active=True,
    )
    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    store.add(record)
    store.set_active(record.id)

    active = store.active_for_key("object_detection", "yolo")
    assert active is not None
    assert active.classes == ["screw", "nut"]
    assert active.key == "object_detection::yolo"


def test_model_store_round_trips_classes(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    store.add(record)

    reloaded = ModelStore(manifest).get(record.id)
    assert reloaded is not None
    assert reloaded.classes == ["screw", "nut"]


def test_resolve_active_model_includes_classes(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    store.add(record)
    store.set_active(record.id)

    resolution = resolve_active_model(
        "object_detection",
        "yolo",
        manifest=manifest,
        base_dir=tmp_path,
    )
    assert resolution.source == "manifest"
    assert resolution.classes == ("screw", "nut")
    assert resolution.threshold == pytest.approx(0.25)


def test_detections_from_results_plain_detect_pixel_coords():
    boxes = _fake_boxes(
        [
            (10, 20, 50, 60, 0.9, 0),
            (5, 5, 15, 15, 0.1, 1),
        ]
    )
    detections = detections_from_ultralytics_results(
        [MagicMock(boxes=boxes, obb=None, names=["screw", "nut"])],
        class_names=["screw", "nut"],
        image_shape=(100, 100),
        confidence_threshold=0.25,
        max_detections=10,
        task="detect",
    )
    assert len(detections) == 1
    item = detections[0]
    assert isinstance(item, Detection)
    assert item.class_name == "screw"
    assert item.cx == pytest.approx(30.0)
    assert item.cy == pytest.approx(40.0)
    assert item.width_px == pytest.approx(40.0)
    assert item.height_px == pytest.approx(40.0)
    assert item.angle_deg is None
    assert item.confidence == pytest.approx(0.9)


def test_detections_from_results_obb_uses_degrees_and_center():
    obb = _fake_obb([(50.0, 60.0, 20.0, 10.0, np.pi / 2, 0.88, 1)])
    detections = detections_from_ultralytics_results(
        [MagicMock(obb=obb, boxes=None, names=["screw", "nut"])],
        class_names=["screw", "nut"],
        image_shape=(200, 200),
        confidence_threshold=0.25,
        max_detections=10,
        task="obb",
    )
    assert len(detections) == 1
    item = detections[0]
    assert item.cx == pytest.approx(50.0)
    assert item.cy == pytest.approx(60.0)
    assert item.width_px == pytest.approx(20.0)
    assert item.height_px == pytest.approx(10.0)
    assert item.angle_deg == pytest.approx(90.0)
    assert item.class_name == "nut"


def test_detection_count_matches_list_length():
    boxes = _fake_boxes([(0, 0, 40, 40, 0.95, 0), (50, 50, 70, 70, 0.8, 1)])
    detections = detections_from_ultralytics_results(
        [MagicMock(boxes=boxes, obb=None, names=["screw", "nut"])],
        class_names=["screw", "nut"],
        image_shape=(100, 100),
        confidence_threshold=0.25,
        max_detections=10,
        task="detect",
    )
    assert len(detections) == 2
    tool = MagicMock()
    tool.detect.return_value = detections
    node = ObjectDetectNode("od", detector=tool, preset="demo|od-1")
    graph = PipelineGraph()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    graph.add_node(SourceImageNode("source", image))
    graph.add_node(node)
    graph.add_edge(Edge("source", "image", "od", "image"))

    result = execute(graph)
    assert result.outputs["od"]["count"].data == len(detections)
    assert len(result.outputs["od"]["detection_list"].data) == len(detections)


def test_format_detection_rows_includes_pose_and_count():
    detections = [
        _sample_detection(cx=12.5, cy=34.0, angle_deg=None, confidence=0.91),
        _sample_detection(
            cx=80.0,
            cy=90.0,
            width_px=12.0,
            height_px=8.0,
            angle_deg=45.0,
            class_id=1,
            class_name="nut",
            confidence=0.77,
        ),
    ]
    text = format_detection_rows(detections, count=len(detections))
    assert "Detections: 2" in text
    assert "#1  screw  (12.5, 34.0)  —°  0.91" in text
    assert "#2  nut  (80.0, 90.0)  45.0°  0.77" in text


def test_run_detection_uses_predictor_once():
    calls: list[np.ndarray] = []

    def predictor(bgr: np.ndarray):
        calls.append(bgr.copy())
        boxes = _fake_boxes([(0, 0, 40, 40, 0.95, 0)])
        return [MagicMock(boxes=boxes, obb=None)]

    image = np.zeros((80, 80, 3), dtype=np.uint8)
    detections = run_detection(
        predictor,
        image,
        class_names=["screw"],
        confidence_threshold=0.25,
        max_detections=5,
    )
    assert len(calls) == 1
    assert len(detections) == 1


def test_object_detect_node_outputs_detection_list_and_count():
    tool = MagicMock()
    tool.detect.return_value = [_sample_detection()]
    node = ObjectDetectNode("od", detector=tool, preset="demo|od-1")
    graph = PipelineGraph()
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    graph.add_node(SourceImageNode("source", image))
    graph.add_node(node)
    graph.add_edge(Edge("source", "image", "od", "image"))

    result = execute(graph)
    assert result.outputs["od"]["count"].data == 1
    assert len(result.outputs["od"]["detection_list"].data) == 1
    tool.detect.assert_called_once()


def test_object_detect_node_defaults():
    defaults = default_node_config("ObjectDetectNode")
    assert defaults["tool"] == "ObjectDetection"
    assert defaults["confidence"] == pytest.approx(DEFAULT_CONFIDENCE_THRESHOLD)
    assert defaults["max_detections"] == 100
    assert defaults["class_allowlist"] == []


def test_pipeline_serialization_round_trip(tmp_path: Path, monkeypatch):
    from core.models.store import ModelStore

    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    store.add(record)
    preset = format_model_preset(record)

    loaded_tool = ObjectDetectionLoadedTool(
        class_names=["screw"],
        task="detect",
        confidence_threshold=0.3,
        max_detections=5,
        class_allowlist=[],
        image_size=640,
        default_threshold=0.25,
        _predictor=MagicMock(),
    )
    loaded_tool.detect = MagicMock(
        return_value=[
            Detection(
                cx=32.0,
                cy=32.0,
                width_px=32.0,
                height_px=32.0,
                angle_deg=None,
                class_id=0,
                class_name="screw",
                confidence=0.8,
            )
        ]
    )

    def _fake_load_tool(name, ctx):
        assert ctx.preset == preset
        return loaded_tool

    monkeypatch.setattr("core.pipeline.serialization.load_tool", _fake_load_tool)
    monkeypatch.setattr("core.models.presets.default_store", lambda: store)

    config = {
        "tool": "ObjectDetection",
        "preset": preset,
        "confidence": 0.3,
        "max_detections": 5,
        "class_allowlist": [],
    }
    scene = np.zeros((100, 100, 3), dtype=np.uint8)
    doc = PipelineDocument(
        version=PIPELINE_VERSION,
        nodes=[
            SerializedNode(id="source", type="SourceImageNode", x=0, y=0, config={}),
            SerializedNode(
                id="od",
                type="ObjectDetectNode",
                x=0,
                y=0,
                config=config,
            ),
        ],
        edges=[SerializedEdge("source", "image", "od", "image")],
    )
    payload = document_to_dict(doc)
    reloaded = document_from_dict(payload)
    graph = build_runtime_graph(reloaded, source_image=scene)
    result = execute(graph)
    assert result.outputs["od"]["count"].data == 1


def test_object_detection_tool_load_prepare_once(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    preset = format_model_preset(record)

    predictor = MagicMock()
    predictor.detect = MagicMock(return_value=[])
    loaded_tool = ObjectDetectionLoadedTool(
        class_names=["screw", "nut"],
        task="detect",
        confidence_threshold=0.25,
        max_detections=10,
        class_allowlist=[],
        image_size=640,
        default_threshold=0.25,
        _predictor=MagicMock(),
    )

    with patch("core.models.presets.resolve_record_for_preset", return_value=record):
        with patch(
            "core.tools.object_detection_tool._load_yolo_predictor",
            return_value=(loaded_tool._predictor, ["screw", "nut"]),
        ) as load_mock:
            tool = ObjectDetectionTool().load(
                ToolLoadContext(preset=preset, config={"confidence": 0.4})
            )

    load_mock.assert_called_once_with(str(weights))
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    with patch.object(tool, "detect", wraps=tool.detect):
        with patch(
            "core.tools.object_detection_tool.run_detection",
            return_value=[],
        ) as run_mock:
            tool.detect(image)
            tool.detect(image)
    assert run_mock.call_count == 2
    assert run_mock.call_args_list[0].args[1] is image


def test_list_detection_model_presets_filters_category(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    od_weights = tmp_path / "od.pt"
    od_weights.write_bytes(b"od")
    ad_weights = tmp_path / "ad.pth"
    ad_weights.write_bytes(b"ad")

    store.add(_record(od_weights, record_id="od-1"))
    store.add(
        ModelRecord(
            id="ad-1",
            name="AD Model",
            method="patchwork",
            category="anomaly_detection",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            num_train_images=1,
            threshold=0.5,
            weights_path=str(ad_weights),
            source_data_path=None,
            is_active=True,
        )
    )

    presets = list_detection_model_presets(store=store)
    assert len(presets) == 1
    assert presets[0].endswith("|od-1")


def test_normalize_object_detection_config_uses_active_model(tmp_path: Path):
    from core.models.presets import format_model_preset
    from core.models.store import ModelStore
    from core.tools.registry import normalize_object_detection_config

    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    store.add(record)
    store.set_active(record.id)

    config = {"tool": "ObjectDetection", "preset": ""}
    with patch("core.models.presets.default_store", return_value=store):
        normalize_object_detection_config(config)

    assert config["preset"] == format_model_preset(record)


def test_build_runtime_node_resolves_empty_preset_from_active(tmp_path: Path, monkeypatch):
    from core.models.presets import format_model_preset
    from core.models.store import ModelStore
    from core.pipeline.serialization import SerializedNode, build_runtime_node
    from core.tools.object_detection_tool import ObjectDetectionLoadedTool

    manifest = tmp_path / "manifest.json"
    store = ModelStore(manifest)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    record = _record(weights)
    store.add(record)
    store.set_active(record.id)
    preset = format_model_preset(record)

    loaded_tool = ObjectDetectionLoadedTool(
        class_names=["screw"],
        task="detect",
        confidence_threshold=0.25,
        max_detections=10,
        class_allowlist=[],
        image_size=640,
        default_threshold=0.25,
        _predictor=MagicMock(),
    )

    node = SerializedNode(
        id="objectdetect_1",
        type="ObjectDetectNode",
        x=0,
        y=0,
        config={"tool": "ObjectDetection", "preset": ""},
    )

    with patch("core.models.presets.default_store", return_value=store):
        with patch("core.pipeline.serialization.load_tool", return_value=loaded_tool):
            runtime = build_runtime_node(node)

    assert runtime.preset == preset


def test_load_yolo_predictor_requires_ultralytics(tmp_path: Path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    monkeypatch.setattr(
        "core.tools.yolo_trainer.ultralytics_available",
        lambda: False,
    )

    with pytest.raises(ImportError, match="pip install ultralytics"):
        from core.tools.object_detection_tool import _load_yolo_predictor

        _load_yolo_predictor(str(weights))


def test_load_yolo_predictor_rejects_dummy_weights(tmp_path: Path, monkeypatch):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"DUMMY_YOLO_WEIGHTS")

    monkeypatch.setattr(
        "core.tools.yolo_trainer.ultralytics_available",
        lambda: True,
    )

    with pytest.raises(ValueError, match="dummy trainer"):
        from core.tools.object_detection_tool import _load_yolo_predictor

        _load_yolo_predictor(str(weights))


def test_load_yolo_predictor_caches_by_weights_file(tmp_path: Path, monkeypatch):
    import core.tools.object_detection_tool as odt

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    calls = {"n": 0}

    def _fake_build(path):
        calls["n"] += 1
        return (odt._YoloPredictor(_model=object()), ["a"])

    monkeypatch.setattr(odt, "_build_yolo_predictor", _fake_build)
    odt.clear_object_detection_model_cache()

    first = odt._load_yolo_predictor(str(weights))
    second = odt._load_yolo_predictor(str(weights))
    assert first is second  # reused from cache
    assert calls["n"] == 1  # built only once

    # A retrained file at the same path (new mtime) invalidates the entry.
    weights.write_bytes(b"weights-v2")
    os.utime(weights, (weights.stat().st_atime, weights.stat().st_mtime + 5))
    third = odt._load_yolo_predictor(str(weights))
    assert third is not first
    assert calls["n"] == 2

    odt.clear_object_detection_model_cache()
    odt._load_yolo_predictor(str(weights))
    assert calls["n"] == 3  # cache cleared → rebuilt


def test_create_trainer_routes_object_detection(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("core.models.trainer_factory.USE_DUMMY", True)
    trainer = create_trainer(tmp_path / "models")
    assert isinstance(trainer, _ModuleTrainer)

    config = TrainConfig(
        name="OD",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={"model_id": "route-od", "classes": ["a"]},
    )
    result = trainer.train(config, lambda _p, _m: None)
    assert result.metrics["trainer"] == "dummy_detection"


@pytest.mark.skipif(not ULTRALYTICS_INTEGRATION, reason="ultralytics/torch not installed")
def test_yolo_trainer_integration_requires_dataset(tmp_path: Path):
    trainer = YoloTrainer(tmp_path / "models")
    config = TrainConfig(
        name="YOLO Integration",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={"dataset_path": str(tmp_path / "missing")},
    )
    with pytest.raises(ValueError, match="Classes are required"):
        trainer.train(config, lambda _p, _m: None)


def test_validate_yolo_dataset_path_rejects_mvtec_ad_layout(tmp_path: Path):
    from core.tools.yolo_trainer import validate_yolo_dataset_path

    screw_root = tmp_path / "screw"
    (screw_root / "train" / "good").mkdir(parents=True)
    (screw_root / "ground_truth").mkdir()
    good_only = screw_root / "train" / "good"

    with pytest.raises(FileNotFoundError, match="MVTec Anomaly Detection"):
        validate_yolo_dataset_path(str(good_only))


def test_validate_yolo_dataset_path_accepts_data_yaml(tmp_path: Path):
    from core.tools.yolo_trainer import validate_yolo_dataset_path

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: [screw]\n", encoding="utf-8")
    assert validate_yolo_dataset_path(str(tmp_path)) == data_yaml


def test_ensure_data_yaml_generates_from_yolo_layout(tmp_path: Path):
    from core.tools.yolo_trainer import _ensure_data_yaml

    train_images = tmp_path / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")
    val_images = tmp_path / "images" / "val"
    val_images.mkdir(parents=True)
    (val_images / "sample.jpg").write_bytes(b"jpg")

    data_yaml = _ensure_data_yaml(str(tmp_path), ["screw", "nut"], write=True)
    assert data_yaml.is_file()
    text = data_yaml.read_text(encoding="utf-8")
    assert "train: images/train" in text
    assert "val: images/val" in text
    assert "0: screw" in text
    assert "1: nut" in text


def test_validate_yolo_dataset_path_accepts_scaffoldable_layout(tmp_path: Path):
    from core.tools.yolo_trainer import validate_yolo_dataset_path

    train_images = tmp_path / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")

    resolved = validate_yolo_dataset_path(str(tmp_path), classes=["screw"])
    assert resolved == tmp_path / "data.yaml"
    assert not resolved.exists()


def test_validate_yolo_dataset_path_rejects_detect_labels_for_obb_task(tmp_path: Path):
    from core.tools.yolo_trainer import validate_yolo_dataset_path

    labels = tmp_path / "labels" / "train"
    labels.mkdir(parents=True)
    (labels / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.3\n",
        encoding="utf-8",
    )
    (tmp_path / "data.yaml").write_text("names: [screw]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="OBB training requires"):
        validate_yolo_dataset_path(str(tmp_path), classes=["screw"], task="obb")


def test_format_detection_rows_shows_detect_task_hint_when_angles_missing():
    text = format_detection_rows(
        [
            _sample_detection(cx=12.5, cy=34.0, angle_deg=None, confidence=0.91),
        ],
        model_task="detect",
    )
    assert "(model: detect)" in text
    assert "Task = Detect" in text
    assert "Task = OBB" in text


def test_dummy_detection_trainer_writes_data_yaml(tmp_path: Path):
    dataset = tmp_path / "dataset"
    train_images = dataset / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")

    trainer = DummyDetectionTrainer(tmp_path / "models")
    config = TrainConfig(
        name="OD",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={
            "model_id": "od-auto-yaml",
            "dataset_path": str(dataset),
            "classes": ["screw"],
        },
    )
    trainer.train(config, lambda _p, _m: None)
    data_yaml = dataset / "data.yaml"
    assert data_yaml.is_file()
    assert "0: screw" in data_yaml.read_text(encoding="utf-8")


def test_dummy_detection_trainer_reads_class_names_from_yaml_not_dialog(tmp_path: Path):
    dataset = tmp_path / "dataset"
    train_images = dataset / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {dataset.as_posix()}",
                "train: images/train",
                "val: images/train",
                "names:",
                "  0: x",
                "  1: y",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    trainer = DummyDetectionTrainer(tmp_path / "models")
    config = TrainConfig(
        name="OD dummy yaml",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={
            "model_id": "dummy-yaml-roundtrip",
            "dataset_path": str(dataset),
            "classes": ["a", "b"],
        },
    )
    result = trainer.train(config, lambda _p, _m: None)
    assert result.metrics["classes"] == ["x", "y"]
    assert result.metrics["classes"] != ["a", "b"]


@pytest.mark.skipif(ULTRALYTICS_INTEGRATION, reason="only meaningful when ultralytics is absent")
def test_ultralytics_integration_skipped_when_missing():
    assert ultralytics_available() is False


def test_normalize_axis_angle_deg_maps_to_zero_one_eighty():
    samples = (
        0.0,
        -np.pi / 4,
        np.pi / 2,
        (3 * np.pi / 4) - 1e-9,
        np.pi,
        2.5,
    )
    for rotation_rad in samples:
        angle = normalize_axis_angle_deg(rotation_rad)
        assert 0.0 <= angle < 180.0, f"out of range for r={rotation_rad!r}: {angle}"
    assert normalize_axis_angle_deg(0.0) == pytest.approx(0.0)
    assert normalize_axis_angle_deg(np.pi / 2) == pytest.approx(90.0)
    assert normalize_axis_angle_deg(np.pi) == pytest.approx(0.0)
    assert normalize_axis_angle_deg(-np.pi / 4) == pytest.approx(135.0)


def test_detections_from_results_obb_angle_in_zero_three_sixty():
    obb = _fake_obb([(10.0, 10.0, 8.0, 4.0, -np.pi / 4, 0.9, 0)])
    detections = detections_from_ultralytics_results(
        [MagicMock(obb=obb, boxes=None, names=["screw"])],
        class_names=["screw"],
        image_shape=(100, 100),
        confidence_threshold=0.25,
        max_detections=10,
        task="obb",
    )
    assert len(detections) == 1
    angle = detections[0].angle_deg
    assert angle is not None
    assert 0.0 <= angle < 360.0
    assert angle == pytest.approx(315.0)


def test_detections_from_results_detect_ignores_obb_even_when_present():
    obb = _fake_obb([(50.0, 60.0, 20.0, 10.0, np.pi / 2, 0.99, 0)])
    boxes = _fake_boxes([(10, 20, 50, 60, 0.9, 0)])
    detections = detections_from_ultralytics_results(
        [MagicMock(obb=obb, boxes=boxes, names=["screw"])],
        class_names=["screw"],
        image_shape=(100, 100),
        confidence_threshold=0.25,
        max_detections=10,
        task="detect",
    )
    assert len(detections) == 1
    assert detections[0].angle_deg is None
    assert detections[0].cx == pytest.approx(30.0)


def test_warn_class_name_mismatch_logs(caplog):
    with caplog.at_level("WARNING"):
        warn_class_name_mismatch(["a", "b"], ["x", "y"], preset="demo|od-1")
    assert "class-name mismatch" in caplog.text


def test_yolo_trainer_reads_class_names_from_data_yaml_not_dialog(tmp_path: Path, monkeypatch):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {tmp_path.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: x",
                "  1: y",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert read_class_names_from_data_yaml(data_yaml) == ["x", "y"]

    best_pt = tmp_path / "models" / "yaml-roundtrip" / "train" / "weights" / "best.pt"
    best_pt.parent.mkdir(parents=True)
    best_pt.write_bytes(b"FAKE_WEIGHTS")

    class FakeMetrics:
        map50 = 0.42
        map = 0.21

    class FakeTrainer:
        metrics = FakeMetrics()

    class FakeModel:
        trainer = FakeTrainer()

        def add_callback(self, *_args, **_kwargs) -> None:
            return None

        def train(self, **_kwargs) -> None:
            return None

    monkeypatch.setattr("ultralytics.YOLO", lambda _weights: FakeModel())
    monkeypatch.setattr(
        "core.tools.yolo_trainer.ultralytics_available",
        lambda: True,
    )

    trainer = YoloTrainer(tmp_path / "models")
    config = TrainConfig(
        name="YAML names",
        method="yolo",
        category="object_detection",
        image_paths=[],
        params={
            "model_id": "yaml-roundtrip",
            "dataset_path": str(data_yaml),
            "classes": ["a", "b"],
            "epochs": 1,
            "task": "obb",
            "model_variant": "yolo11n-obb",
        },
    )
    result = trainer.train(config, lambda _p, _m: None)
    assert result.metrics["classes"] == ["x", "y"]
    assert result.metrics["task"] == "obb"


def test_model_store_migrates_missing_task_to_detect(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": "legacy-od",
                    "name": "Legacy OD",
                    "method": "yolo",
                    "category": "object_detection",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "num_train_images": 1,
                    "threshold": 0.25,
                    "weights_path": str(weights),
                    "source_data_path": None,
                    "classes": ["screw"],
                    "is_active": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    store = ModelStore(manifest)
    record = store.get("legacy-od")
    assert record is not None
    assert record.task == "detect"

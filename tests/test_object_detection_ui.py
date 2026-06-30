"""Qt UI tests for Object Detection Phase 2."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from core.models.records import ModelRecord
from core.object_detection import Detection, format_detection_rows
from core.pipeline.serialization import default_node_config
from ui.pipeline.canvas import PALETTE_SECTIONS
from ui.pipeline.display_mapping import norm_bbox_to_display_rect
from ui.theme import KIND_COLORS

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("PySide6") is None,
    reason="PySide6 not installed",
)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def _od_record(tmp_path: Path) -> ModelRecord:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    return ModelRecord(
        id="od-ui-1",
        name="Screw Detector",
        method="yolo",
        category="object_detection",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=12,
        threshold=0.25,
        weights_path=str(weights),
        source_data_path=str(tmp_path / "dataset"),
        params={
            "epochs": 30,
            "img_size": 640,
            "model_variant": "yolov8n",
            "classes": ["screw", "nut"],
        },
        metrics={"mAP50": 0.8123, "mAP50-95": 0.55},
        classes=["screw", "nut"],
        is_active=True,
    )


def test_palette_registers_object_detect_node():
    section_titles = [title for title, _node_types in PALETTE_SECTIONS]
    assert "Object Detection" in section_titles
    od_nodes = next(nodes for title, nodes in PALETTE_SECTIONS if title == "Object Detection")
    assert od_nodes == ["ObjectDetectNode", "ImageClassifyNode"]


def test_detection_list_port_color_is_distinct(qapp):
    detection = KIND_COLORS["detection_list"].getRgb()[:3]
    blob_list = KIND_COLORS["blob_list"].getRgb()[:3]
    match_list = KIND_COLORS["match_list"].getRgb()[:3]
    assert detection != blob_list
    assert detection != match_list


def test_train_dialog_module_switch_swaps_stacked_page(qapp, tmp_path):
    from PySide6.QtWidgets import QStackedWidget

    from ui.models_tab import TrainModelDialog, _AnomalyDetectionTrainPage, _ObjectDetectionTrainPage
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    vm = ModelsTabViewModel(models_root_path=tmp_path)
    dialog = TrainModelDialog(parent=None, view_model=vm)
    stack = dialog.findChild(QStackedWidget)
    assert stack is not None

    ad_index = dialog._module_ids.index("anomaly_detection")
    od_index = dialog._module_ids.index("object_detection")

    dialog.module_combo.setCurrentIndex(ad_index)
    qapp.processEvents()
    assert stack.currentWidget().__class__ is _AnomalyDetectionTrainPage

    dialog.module_combo.setCurrentIndex(od_index)
    qapp.processEvents()
    assert stack.currentWidget().__class__ is _ObjectDetectionTrainPage


def test_train_dialog_od_validation_requires_dataset_and_classes(qapp, tmp_path):
    from ui.models_tab import TrainModelDialog, _ObjectDetectionTrainPage
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    vm = ModelsTabViewModel(models_root_path=tmp_path)
    dialog = TrainModelDialog(parent=None, view_model=vm)
    dialog.name_edit.setText("OD Test")
    od_index = dialog._module_ids.index("object_detection")
    dialog.module_combo.setCurrentIndex(od_index)
    qapp.processEvents()

    page = dialog._current_page()
    assert isinstance(page, _ObjectDetectionTrainPage)

    with pytest.raises(ValueError, match="Dataset folder"):
        dialog.build_config(record_id="od-new")

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    page._folder_path = str(dataset_dir)
    page.folder_label.setText(page._folder_path)
    page.classes_edit.setText("screw")
    with pytest.raises(ValueError, match="YOLO layout"):
        dialog.build_config(record_id="od-new")

    train_images = dataset_dir / "images" / "train"
    train_images.mkdir(parents=True)
    (train_images / "sample.jpg").write_bytes(b"jpg")
    page.classes_edit.setText("")
    with pytest.raises(ValueError, match="At least one class"):
        dialog.build_config(record_id="od-new")

    page.classes_edit.setText("screw, nut")
    config = dialog.build_config(record_id="od-new")
    assert not (dataset_dir / "data.yaml").exists()

    page.classes_edit.setText("screw, nut")
    config = dialog.build_config(record_id="od-new")
    assert config.category == "object_detection"
    assert config.method == "yolo"
    assert config.params["dataset_path"] == str(dataset_dir)
    assert config.params["classes"] == ["screw", "nut"]
    assert config.params["epochs"] == 50
    assert config.params["img_size"] == 640
    assert config.params["model_variant"] == "yolov8n"


def test_model_table_shows_od_class_count_and_map50(qapp, tmp_path):
    from PySide6.QtCore import Qt

    from ui.models_tab import COLUMNS, ModelTableModel
    from ui.viewmodels.models_tab_vm import ModelsTabViewModel

    vm = ModelsTabViewModel(models_root_path=tmp_path)
    model = ModelTableModel()
    model.bind_view_model(vm)
    ad = ModelRecord(
        id="ad-1",
        name="AD Model",
        method="patchwork",
        category="anomaly_detection",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=5,
        threshold=0.5,
        weights_path=str(tmp_path / "ad.pth"),
        source_data_path=None,
        is_active=False,
    )
    od = _od_record(tmp_path)
    model.set_records([ad, od])

    classes_col = COLUMNS.index("Classes")
    map_col = COLUMNS.index("mAP50")
    assert model.data(model.index(0, classes_col), Qt.DisplayRole) == ""
    assert model.data(model.index(0, map_col), Qt.DisplayRole) == ""
    assert model.data(model.index(1, classes_col), Qt.DisplayRole) == "2"
    assert model.data(model.index(1, map_col), Qt.DisplayRole) == "0.8123"
    assert "screw" in str(model.data(model.index(1, classes_col), Qt.ToolTipRole))


def test_object_detect_node_properties_round_trip(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QListWidget

    from ui.pipeline.canvas import NodeGraphicsItem
    from ui.pipeline.node_properties import open_node_properties

    record = _od_record(tmp_path)
    preset = f"{record.name}|{record.id}"

    with patch("ui.pipeline.node_properties.list_detection_model_presets", return_value=[preset]):
        with patch("ui.pipeline.node_properties.resolve_record_for_preset", return_value=record):
            node = NodeGraphicsItem("od", "ObjectDetectNode")
            node.config.update(
                {
                    "tool": "ObjectDetection",
                    "preset": preset,
                    "confidence": 0.35,
                    "max_detections": 12,
                    "class_allowlist": [0],
                }
            )
            dialog = open_node_properties(
                node,
                on_load_tool=lambda *_args: None,
                on_pick_roi=lambda *_args: None,
            )
            preset_combo = dialog.findChild(QComboBox)
            confidence_spin = dialog.findChild(QDoubleSpinBox)
            class_list = dialog.findChild(QListWidget)
            assert preset_combo is not None
            assert confidence_spin is not None
            assert class_list is not None
            assert preset_combo.currentData() == preset
            assert confidence_spin.value() == pytest.approx(0.35)
            assert class_list.count() == 2
            assert class_list.item(0).checkState() == Qt.Checked
            assert class_list.item(1).checkState() == Qt.Unchecked


def test_overlay_mapping_reuses_display_mapping_helpers():
    detection = Detection(
        cx=40.0,
        cy=60.0,
        width_px=120.0,
        height_px=75.0,
        angle_deg=None,
        class_id=0,
        class_name="screw",
        confidence=0.91,
    )
    content = (5.0, 10.0, 200.0, 150.0)
    from ui.pipeline.display_mapping import detection_box_corners_display

    corners = detection_box_corners_display(
        detection.cx,
        detection.cy,
        detection.width_px,
        detection.height_px,
        detection.angle_deg,
        400,
        300,
        content,
    )
    assert len(corners) == 4
    xs = [point[0] for point in corners]
    assert max(xs) > min(xs)


def test_detection_center_display_maps_pixel_center():
    from ui.pipeline.display_mapping import detection_center_display

    center = detection_center_display(40.0, 60.0, 400, 300, (5.0, 10.0, 200.0, 150.0))
    assert center[0] == pytest.approx(25.0)
    assert center[1] == pytest.approx(40.0)


def test_detection_axis_display_points_along_heading():
    import math

    from ui.pipeline.display_mapping import (
        detection_axis_display,
        detection_axis_from_corners_display,
        detection_box_corners_display,
    )

    content = (0.0, 0.0, 100.0, 100.0)
    axis = detection_axis_display(
        50.0,
        50.0,
        40.0,
        20.0,
        0.0,
        100,
        100,
        content,
    )
    assert axis is not None
    center, tip, tail = axis
    assert tip[0] > center[0]
    assert tail[0] < center[0]

    axis_180 = detection_axis_display(
        50.0,
        50.0,
        40.0,
        20.0,
        180.0,
        100,
        100,
        content,
    )
    assert axis_180 is not None
    _, tip_180, tail_180 = axis_180
    assert tip_180[0] < center[0]
    assert tail_180[0] > center[0]

    rotated_corners = detection_box_corners_display(
        100.0,
        100.0,
        80.0,
        20.0,
        45.0,
        200,
        200,
        (0.0, 0.0, 200.0, 200.0),
    )
    rot_center, rot_tip, _ = detection_axis_from_corners_display(rotated_corners, 45.0)
    axis_angle = math.degrees(math.atan2(rot_tip[1] - rot_center[1], rot_tip[0] - rot_center[0]))
    assert axis_angle == pytest.approx(45.0, abs=1.5)


def test_detection_axis_display_for_detect_uses_box_long_side():
    from ui.pipeline.display_mapping import detection_axis_display

    axis = detection_axis_display(
        50.0,
        50.0,
        60.0,
        20.0,
        None,
        100,
        100,
        (0.0, 0.0, 100.0, 100.0),
    )
    assert axis is not None
    center, tip, tail = axis
    assert tip[1] == pytest.approx(center[1])
    assert tail[1] == pytest.approx(center[1])


def test_detection_xy_axes_display_uses_perpendicular_y_for_obb():
    import math

    from ui.pipeline.detection_overlay import detection_xy_axes_display

    content = (0.0, 0.0, 100.0, 100.0)
    detection = Detection(
        cx=50.0,
        cy=50.0,
        width_px=40.0,
        height_px=20.0,
        angle_deg=0.0,
        confidence=0.9,
        class_id=0,
        class_name="screw",
    )
    center, x_tail, x_tip, y_tail, y_tip = detection_xy_axes_display(
        None,
        detection,
        100,
        100,
        content,
    )
    assert x_tip[0] > center[0]
    assert x_tail[0] < center[0]
    x_angle = math.degrees(math.atan2(x_tip[1] - center[1], x_tip[0] - center[0]))
    y_angle = math.degrees(math.atan2(y_tip[1] - center[1], y_tip[0] - center[0]))
    assert x_angle == pytest.approx(0.0, abs=1.0)
    assert y_angle == pytest.approx(90.0, abs=1.0)


def test_detection_xy_axes_display_uses_image_axes_for_detect():
    from ui.pipeline.detection_overlay import detection_xy_axes_display

    content = (0.0, 0.0, 100.0, 100.0)
    detection = Detection(
        cx=50.0,
        cy=50.0,
        width_px=40.0,
        height_px=20.0,
        angle_deg=None,
        confidence=0.9,
        class_id=0,
        class_name="screw",
    )
    center, x_tail, x_tip, y_tail, y_tip = detection_xy_axes_display(
        None,
        detection,
        100,
        100,
        content,
    )
    assert x_tip[0] > center[0]
    assert y_tip[1] > center[1]
    assert x_tip[1] == pytest.approx(center[1])
    assert y_tip[0] == pytest.approx(center[0])


def test_detection_xy_axes_pixel_follows_heading_not_perpendicular():
    import math

    from ui.pipeline.display_mapping import detection_xy_axes_pixel

    center, x_tail, x_tip, y_tail, y_tip = detection_xy_axes_pixel(
        100.0,
        100.0,
        80.0,
        20.0,
        138.6,
    )
    x_angle = math.degrees(math.atan2(x_tip[1] - center[1], x_tip[0] - center[0]))
    y_angle = math.degrees(math.atan2(y_tip[1] - center[1], y_tip[0] - center[0]))
    assert x_angle == pytest.approx(138.6, abs=1.0)
    assert abs((y_angle - x_angle) % 180.0) == pytest.approx(90.0, abs=1.0)


def test_detection_axis_display_none_for_degenerate_box():
    from ui.pipeline.display_mapping import detection_axis_display

    assert (
        detection_axis_display(
            10.0,
            10.0,
            0.0,
            10.0,
            45.0,
            100,
            100,
            (0.0, 0.0, 100.0, 100.0),
        )
        is None
    )


def test_result_label_detection_overlay_survives_resize(qapp):
    from ui.widgets import ResultLabel

    detections = [
        Detection(
            cx=60.0,
            cy=60.0,
            width_px=90.0,
            height_px=90.0,
            angle_deg=None,
            class_id=0,
            class_name="screw",
            confidence=0.91,
        )
    ]
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (120, 120), (180, 180, 180), -1)

    label = ResultLabel()
    label.resize(320, 240)
    label.set_detection_overlay(image, detections, len(detections))
    label._render()
    qapp.processEvents()
    first = label.pixmap()
    assert first is not None and not first.isNull()

    label.resize(640, 360)
    label._render()
    qapp.processEvents()
    second = label.pixmap()
    assert second is not None and not second.isNull()
    assert second.width() > first.width()


def test_result_label_detection_overlay_without_source_image(qapp):
    from ui.widgets import ResultLabel

    label = ResultLabel()
    label.resize(300, 300)
    label.set_detection_overlay(None, [], 0)
    label._render()
    qapp.processEvents()
    pix = label.pixmap()
    assert pix is not None and not pix.isNull()


def test_format_detection_rows_ui_result_panel_text():
    text = format_detection_rows(
        [
            Detection(
                cx=10.0,
                cy=10.0,
                width_px=20.0,
                height_px=20.0,
                angle_deg=None,
                confidence=0.9,
                class_id=0,
                class_name="screw",
            ),
            Detection(
                cx=20.0,
                cy=20.0,
                width_px=20.0,
                height_px=20.0,
                angle_deg=30.0,
                confidence=0.8,
                class_id=1,
                class_name="nut",
            ),
        ],
        count=2,
    )
    assert "Detections: 2" in text
    assert "—°" in text
    assert "30.0°" in text


def test_result_label_detection_overlay_refresh_on_second_selection(qapp):
    from ui.widgets import ResultLabel

    detections_a = [
        Detection(
            cx=10.0,
            cy=10.0,
            width_px=20.0,
            height_px=20.0,
            angle_deg=None,
            confidence=0.9,
            class_id=0,
            class_name="screw",
        ),
    ]
    detections_b = [
        Detection(
            cx=50.0,
            cy=50.0,
            width_px=20.0,
            height_px=20.0,
            angle_deg=None,
            confidence=0.8,
            class_id=1,
            class_name="nut",
        ),
        Detection(
            cx=20.0,
            cy=20.0,
            width_px=10.0,
            height_px=10.0,
            angle_deg=None,
            confidence=0.7,
            class_id=0,
            class_name="screw",
        ),
    ]

    label = ResultLabel()
    label.resize(280, 280)
    label.set_detection_overlay(None, detections_a, len(detections_a))
    label._render()
    qapp.processEvents()
    first = label.pixmap()

    label.set_detection_overlay(None, detections_b, len(detections_b))
    label._render()
    qapp.processEvents()
    second = label.pixmap()
    assert first is not None and second is not None
    assert not first.isNull() and not second.isNull()


def test_object_detect_node_defaults():
    defaults = default_node_config("ObjectDetectNode")
    assert defaults["tool"] == "ObjectDetection"
    assert defaults["confidence"] == pytest.approx(0.25)
    assert defaults["class_allowlist"] == []

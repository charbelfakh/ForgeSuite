"""Tests for OBB prediction-to-label export (mocked inference)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.models.records import ModelRecord
from core.object_detection import (
    format_yolo_obb_label_line,
    obb_yolo_label_lines_from_ultralytics_results,
)
from core.tools.obb_label_export import predict_to_obb_labels, write_obb_class_files


def _fake_obb_xyxyxyxy(
    rows: list[tuple[int, float, tuple[float, float, float, float, float, float, float, float]]],
):
    """Rows: class_id, confidence, x1,y1,x2,y2,x3,y3,x4,y4 in pixels."""
    corners = np.array(
        [[r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]] for r in rows],
        dtype=np.float32,
    ).reshape(len(rows), 4, 2)
    conf = np.array([r[1] for r in rows], dtype=np.float32)
    cls = np.array([r[0] for r in rows], dtype=np.float32)

    obb = MagicMock()
    obb.xyxyxyxy = MagicMock()
    obb.xyxyxyxy.cpu.return_value.numpy.return_value = corners
    obb.conf = MagicMock()
    obb.conf.cpu.return_value.numpy.return_value = conf
    obb.cls = MagicMock()
    obb.cls.cpu.return_value.numpy.return_value = cls
    obb.__len__ = lambda _self: len(rows)
    return obb


def test_obb_yolo_label_line_has_normalized_corners_and_class():
    obb = _fake_obb_xyxyxyxy(
        [
            (
                2,
                0.9,
                10.0,
                20.0,
                50.0,
                20.0,
                50.0,
                60.0,
                10.0,
                60.0,
            )
        ]
    )
    lines = obb_yolo_label_lines_from_ultralytics_results(
        [MagicMock(obb=obb)],
        image_shape=(100, 100),
        confidence_threshold=0.25,
    )
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "2"
    coords = [float(value) for value in parts[1:]]
    assert len(coords) == 8
    assert all(0.0 <= value <= 1.0 for value in coords)
    assert coords[0] == pytest.approx(0.1)
    assert coords[1] == pytest.approx(0.2)
    assert coords[2] == pytest.approx(0.5)
    assert coords[3] == pytest.approx(0.2)
    assert coords[4] == pytest.approx(0.5)
    assert coords[5] == pytest.approx(0.6)
    assert coords[6] == pytest.approx(0.1)
    assert coords[7] == pytest.approx(0.6)


def test_format_yolo_obb_label_line_rejects_wrong_coord_count():
    with pytest.raises(ValueError, match="eight normalized"):
        format_yolo_obb_label_line(0, (0.1, 0.2, 0.3))


def test_predict_to_obb_labels_writes_empty_txt_for_zero_detections(tmp_path: Path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    image_path = images_dir / "blank.jpg"
    image_path.write_bytes(b"jpg")

    record = ModelRecord(
        id="obb-export",
        name="OBB Export",
        method="yolo",
        category="object_detection",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        num_train_images=1,
        threshold=0.25,
        weights_path=str(tmp_path / "best.pt"),
        source_data_path=None,
        classes=["screw"],
        task="obb",
    )
    (tmp_path / "best.pt").write_bytes(b"weights")

    predictor = MagicMock(return_value=[MagicMock(obb=MagicMock(__len__=lambda _s: 0))])
    fake_bgr = np.zeros((8, 8, 3), dtype=np.uint8)

    with patch("core.tools.obb_label_export.cv2.imread", return_value=fake_bgr):
        with patch("core.tools.obb_label_export._load_obb_predictor", return_value=(predictor, ["screw"])):
            with patch("core.tools.obb_label_export._resolve_model_record", return_value=record):
                summary = predict_to_obb_labels(record, images_dir, labels_dir, conf=0.25)

    label_path = labels_dir / "blank.txt"
    assert label_path.is_file()
    assert label_path.read_text(encoding="utf-8") == ""
    assert summary.images_processed == 1
    assert summary.total_boxes == 0
    assert summary.zero_detection_images == 1
    assert (labels_dir / "classes.txt").read_text(encoding="utf-8") == "screw\n"
    assert "0: screw" in (labels_dir / "data.yaml").read_text(encoding="utf-8")


def test_write_obb_class_files(tmp_path: Path):
    write_obb_class_files(tmp_path, ["alpha", "beta"])
    assert (tmp_path / "classes.txt").read_text(encoding="utf-8") == "alpha\nbeta\n"
    yaml_text = (tmp_path / "data.yaml").read_text(encoding="utf-8")
    assert "0: alpha" in yaml_text
    assert "1: beta" in yaml_text

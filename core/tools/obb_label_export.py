"""Export OBB model predictions to editable YOLO-OBB label files (Qt-free)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from core.models.locations import manifest_path, thresholds_path
from core.models.presets import resolve_record_for_preset
from core.models.records import ModelRecord
from core.models.store import ModelStore
from core.object_detection import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    obb_yolo_label_lines_from_ultralytics_results,
)
from core.tools.object_detection_tool import (
    OBJECT_DETECTION_MODULE,
    _load_yolo_predictor,
    _resolve_class_names,
    _resolve_task,
)
from core.tools.yolo_trainer import _IMAGE_EXTENSIONS

log = logging.getLogger(__name__)

__all__ = [
    "ObbLabelExportSummary",
    "predict_to_obb_labels",
    "write_obb_class_files",
]


@dataclass(frozen=True)
class ObbLabelExportSummary:
    images_processed: int
    total_boxes: int
    zero_detection_images: int


def write_obb_class_files(out_labels_dir: Path | str, class_names: list[str]) -> None:
    """Write ``classes.txt`` and a minimal ``data.yaml`` names block."""
    out_dir = Path(out_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes_path = out_dir / "classes.txt"
    classes_path.write_text(
        "\n".join(str(name) for name in class_names) + ("\n" if class_names else ""),
        encoding="utf-8",
    )

    yaml_lines = ["names:"]
    for index, name in enumerate(class_names):
        yaml_lines.append(f"  {index}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def _resolve_model_record(
    model_record_or_path: ModelRecord | str | Path,
    *,
    store: ModelStore | None = None,
) -> ModelRecord:
    if isinstance(model_record_or_path, ModelRecord):
        return model_record_or_path

    raw = str(model_record_or_path).strip()
    if not raw:
        raise ValueError("model_record_or_path is required")

    path = Path(raw)
    if path.is_file() and path.suffix.lower() == ".pt":
        return ModelRecord(
            id="weights-only",
            name=path.stem,
            method="yolo",
            category=OBJECT_DETECTION_MODULE,
            created_at=datetime.now(timezone.utc),
            num_train_images=0,
            threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            weights_path=str(path.resolve()),
            source_data_path=None,
            classes=[],
            task="obb",
        )

    registry = store or ModelStore(manifest_path(), thresholds_path())
    by_preset = resolve_record_for_preset(raw, store=registry)
    if by_preset is not None:
        return by_preset
    by_id = registry.get(raw)
    if by_id is not None:
        return by_id
    raise FileNotFoundError(
        f"Could not resolve object-detection model {raw!r}. "
        "Pass a .pt weights path, manifest record id, or preset (name|id)."
    )


def _load_obb_predictor(record: ModelRecord) -> tuple[Any, list[str]]:
    task = _resolve_task(record)
    if task != "obb":
        raise ValueError(
            f"Model {record.name!r} has task={task!r}; "
            "predict_to_obb_labels requires an OBB-trained model (task='obb')."
        )

    weights_path = str(record.weights_path)
    predictor, model_names = _load_yolo_predictor(weights_path)
    class_names = _resolve_class_names(record) or model_names
    if not class_names:
        class_names = list(model_names)
    return predictor, class_names


def _iter_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"images_dir not found: {images_dir}")
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No images found in {images_dir}")
    return images


def predict_to_obb_labels(
    model_record_or_path: ModelRecord | str | Path,
    images_dir: str | Path,
    out_labels_dir: str | Path,
    conf: float = DEFAULT_CONFIDENCE_THRESHOLD,
    *,
    store: ModelStore | None = None,
) -> ObbLabelExportSummary:
    """
    Run an OBB model on unlabeled images and write YOLO-OBB ``.txt`` label files.

    Each detection becomes one line: ``class_index x1 y1 x2 y2 x3 y3 x4 y4``
    with normalized corner coordinates. Images with no detections still get an
    empty ``<stem>.txt`` file.
    """
    record = _resolve_model_record(model_record_or_path, store=store)
    predictor, class_names = _load_obb_predictor(record)

    images_root = Path(images_dir)
    labels_root = Path(out_labels_dir)
    labels_root.mkdir(parents=True, exist_ok=True)
    write_obb_class_files(labels_root, class_names)

    total_boxes = 0
    zero_detection_images = 0
    images = _iter_images(images_root)

    for image_path in images:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None or image_bgr.size == 0:
            log.warning("Skipping unreadable image: %s", image_path)
            continue

        results = predictor(image_bgr)
        lines = obb_yolo_label_lines_from_ultralytics_results(
            results,
            image_shape=image_bgr.shape[:2],
            confidence_threshold=float(conf),
        )
        label_path = labels_root / f"{image_path.stem}.txt"
        label_path.write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )
        if lines:
            total_boxes += len(lines)
        else:
            zero_detection_images += 1

    summary = ObbLabelExportSummary(
        images_processed=len(images),
        total_boxes=total_boxes,
        zero_detection_images=zero_detection_images,
    )
    print(
        "OBB label export complete: "
        f"{summary.images_processed} images processed, "
        f"{summary.total_boxes} boxes written, "
        f"{summary.zero_detection_images} images with zero detections."
    )
    return summary

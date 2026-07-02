"""
Ultralytics YOLO training — torch/ultralytics imports isolated to this module.

Implements the core.models.trainer.Trainer protocol for object_detection::yolo.
"""

from __future__ import annotations

import importlib.util
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from core.models.modules import normalize_record_fields, resolve_backend
from core.models.records import TrainConfig, TrainResult
from core.object_detection import DEFAULT_CONFIDENCE_THRESHOLD

DEFAULT_IMG_SIZE = 640
DEFAULT_EPOCHS = 50
DEFAULT_MODEL_VARIANT = "yolov8n"
DEFAULT_OBB_MODEL_VARIANT = "yolo11n-obb"
DEFAULT_SEG_MODEL_VARIANT = "yolo11n-seg"
DEFAULT_CLS_MODEL_VARIANT = "yolo11n-cls"
VALID_OD_TASKS = frozenset({"detect", "obb", "segment", "classify"})
# Tasks that consume the standard YOLO label layout (images + label files).
_LABELLED_OD_TASKS = frozenset({"detect", "obb", "segment"})
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ultralytics_available() -> bool:
    """True when ultralytics and torch are importable."""
    return (
        importlib.util.find_spec("ultralytics") is not None
        and importlib.util.find_spec("torch") is not None
    )


def _looks_like_mvtec_ad_folder(path: Path) -> bool:
    """Heuristic: MVTec AD uses train/good (unlabeled) plus ground_truth, not YOLO labels."""
    root = path
    if path.name == "good" and path.parent.name == "train":
        root = path.parent.parent
    return (root / "train" / "good").is_dir() and (root / "ground_truth").is_dir()


def _has_images(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(
        entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS
        for entry in folder.iterdir()
    )


def _detect_yolo_splits(root: Path) -> tuple[str, str | None] | None:
    """Return relative train/val image paths when a standard YOLO layout is present."""
    layouts = (
        ("images/train", "images/val"),
        ("train/images", "val/images"),
    )
    for train_rel, val_rel in layouts:
        if _has_images(root / train_rel):
            val = val_rel if _has_images(root / val_rel) else None
            return train_rel, val
    if _has_images(root / "images"):
        return "images", None
    return None


def _write_data_yaml(
    data_yaml: Path,
    *,
    dataset_root: Path,
    train: str,
    val: str,
    classes: list[str],
) -> None:
    lines = [
        f"path: {dataset_root.resolve().as_posix()}",
        f"train: {train}",
        f"val: {val}",
        "names:",
    ]
    for index, name in enumerate(classes):
        lines.append(f"  {index}: {name}")
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ensure_data_yaml(
    dataset_path: str,
    classes: list[str],
    *,
    write: bool = True,
) -> Path:
    """
    Resolve data.yaml for training.

    When missing, auto-generate it from the dataset folder layout and class names.
    """
    path = Path(dataset_path)
    if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
        return path

    root = path
    candidate = root / "data.yaml"
    if candidate.is_file():
        return candidate

    if _looks_like_mvtec_ad_folder(root):
        raise FileNotFoundError(
            f"The selected folder ({dataset_path!r}) looks like an MVTec Anomaly "
            "Detection dataset (train/good images only, no bounding boxes). "
            "Object Detection training needs a YOLO-format dataset with labeled "
            "images (typically images/train and labels/train). Use Anomaly Detection "
            "in the Models tab for MVTec data, or prepare a YOLO dataset for "
            "object detection."
        )

    class_names = [str(name).strip() for name in classes if str(name).strip()]
    if not class_names:
        raise ValueError(
            "Classes are required to auto-generate data.yaml when it is missing."
        )

    splits = _detect_yolo_splits(root)
    if splits is None:
        raise FileNotFoundError(
            f"No data.yaml found under {dataset_path!r} and the folder does not "
            "match a YOLO layout (expected images/train or train/images with "
            "image files). Add data.yaml manually or reorganize the dataset."
        )

    train_rel, val_rel = splits
    val_rel = val_rel or train_rel
    if write:
        _write_data_yaml(
            candidate,
            dataset_root=root,
            train=train_rel,
            val=val_rel,
            classes=class_names,
        )
    return candidate


def _labels_train_dir(dataset_path: Path) -> Path | None:
    for candidate in (dataset_path / "labels" / "train", dataset_path / "labels"):
        if candidate.is_dir():
            return candidate
    return None


def sample_label_column_count(dataset_path: Path | str) -> int | None:
    """Return token count on the first non-empty YOLO label line, if any."""
    labels_dir = _labels_train_dir(Path(dataset_path))
    if labels_dir is None:
        return None
    for txt in sorted(labels_dir.glob("*.txt")):
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                return len(parts)
    return None


def validate_yolo_dataset_path(
    dataset_path: str,
    *,
    classes: list[str] | None = None,
    task: str = "detect",
) -> Path:
    """Validate a user-selected dataset path before training starts."""
    folder = str(dataset_path or "").strip()
    if not folder:
        raise ValueError("Dataset folder is required.")
    data_yaml = _ensure_data_yaml(folder, list(classes or []), write=False)
    if _normalize_od_task(task) == "obb":
        ncol = sample_label_column_count(Path(folder))
        if ncol is not None and ncol <= 6:
            raise ValueError(
                "OBB training requires YOLO-OBB labels (class + 4 corner points, 9 values per line). "
                f"This dataset uses {ncol}-value detect labels (class cx cy w h). "
                "Re-export from Roboflow as YOLOv8 OBB, or bootstrap with scripts/predict_to_obb_labels.py."
            )
    return data_yaml


def _read_class_names(data_yaml: Path) -> list[str]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to read YOLO data.yaml class names") from exc

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = payload.get("names", [])
    if isinstance(names, dict):
        ordered_keys = sorted(names.keys(), key=lambda key: int(key) if str(key).isdigit() else str(key))
        return [str(names[key]) for key in ordered_keys]
    if isinstance(names, list):
        return [str(name) for name in names]
    return []


def read_class_names_from_data_yaml(data_yaml: Path | str) -> list[str]:
    """Return class names from a YOLO data.yaml ``names`` block (authoritative source)."""
    return _read_class_names(Path(data_yaml))


def _normalize_od_task(task: str | None) -> str:
    normalized = str(task or "detect").strip().lower()
    if normalized not in VALID_OD_TASKS:
        raise ValueError(
            f"Unsupported object-detection task {task!r}; "
            f"choose from: {', '.join(sorted(VALID_OD_TASKS))}"
        )
    return normalized


# Per-task default base weights and the YOLO weight suffix.
_TASK_DEFAULTS = {
    "obb": (DEFAULT_OBB_MODEL_VARIANT, "-obb"),
    "segment": (DEFAULT_SEG_MODEL_VARIANT, "-seg"),
    "classify": (DEFAULT_CLS_MODEL_VARIANT, "-cls"),
    "detect": (DEFAULT_MODEL_VARIANT, ""),
}


def _default_model_weights(model_variant: str, *, task: str) -> str:
    default_variant, suffix = _TASK_DEFAULTS.get(task, _TASK_DEFAULTS["detect"])
    variant = model_variant.strip() or default_variant
    if variant.endswith(".pt"):
        return variant
    if suffix and not variant.endswith(suffix):
        return f"{variant}{suffix}.pt"
    return f"{variant}.pt"


# Offline cache of pretrained YOLO base weights, resolved from the source tree so
# it works regardless of the current working directory.
_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def _resolve_base_weights(name: str) -> str:
    """Map a base-weight filename to the bundled ``assets/`` copy when present.

    Falls back to *name* unchanged so an explicit path is honoured and, when no
    local copy exists, Ultralytics can download the weights on first use.
    """
    candidate = Path(name)
    if candidate.is_file():
        return name
    bundled = _ASSETS_DIR / candidate.name
    if bundled.is_file():
        return str(bundled)
    return name


class DummyDetectionTrainer:
    """Stand-in trainer for object detection when ultralytics is unavailable."""

    def __init__(self, output_root: Path | str = "models"):
        self._output_root = Path(output_root)

    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult:
        if config.params.get("fail"):
            raise RuntimeError("DummyDetectionTrainer simulated failure")

        from core.models.modules import normalize_module_id

        module_id = normalize_module_id(config.category)
        if module_id != "object_detection":
            raise ValueError(
                f"DummyDetectionTrainer supports object_detection only, not {module_id!r}"
            )

        model_id = str(config.params.get("model_id") or uuid.uuid4())
        dataset_path = str(
            config.params.get("dataset_path")
            or config.params.get("source_data_path")
            or ""
        ).strip()
        dialog_classes = [str(name) for name in (config.params.get("classes") or ["object"])]
        task = _normalize_od_task(str(config.params.get("task", "detect")))
        data_yaml_path: Path | None = None
        # Classify has no YOLO labels (ImageFolder layout) — don't build a data.yaml.
        if dataset_path and task != "classify":
            data_yaml_path = _ensure_data_yaml(dataset_path, dialog_classes, write=True)

        # Match YoloTrainer: authoritative names from data.yaml when one exists.
        if data_yaml_path is not None and data_yaml_path.is_file():
            class_names = read_class_names_from_data_yaml(data_yaml_path)
            if not class_names:
                class_names = dialog_classes
        else:
            # Offline stub with no dataset/data.yaml — echoes the dialog-typed list only.
            class_names = dialog_classes

        started = time.perf_counter()
        ticks = [
            (0, "Preparing YOLO dataset"),
            (40, "Training (simulated)"),
            (80, "Evaluating mAP"),
            (100, "Saving best.pt"),
        ]
        for percent, message in ticks:
            progress(percent, message)

        out_dir = self._output_root / model_id
        weights_dir = out_dir / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_path = weights_dir / "best.pt"
        weights_path.write_bytes(b"DUMMY_YOLO_WEIGHTS")

        duration_s = time.perf_counter() - started
        return TrainResult(
            weights_path=str(weights_path),
            suggested_threshold=float(
                config.params.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
            ),
            num_images=int(config.params.get("num_images", len(config.image_paths) or 1)),
            metrics={
                "trainer": "dummy_detection",
                "method": config.method,
                "category": module_id,
                "mAP50": 0.5,
                "mAP50-95": 0.35,
                "classes": class_names,
                "task": task,
            },
            duration_s=duration_s,
        )


class YoloTrainer:
    """Train YOLOv8/v11 models via ultralytics."""

    def __init__(self, output_root: Path | str = "models", *, device: str = "cpu"):
        self._output_root = Path(output_root)
        self._device = device

    def train(
        self,
        config: TrainConfig,
        progress: Callable[[int, str], None],
    ) -> TrainResult:
        if not ultralytics_available():
            raise ImportError(
                "YOLO training requires ultralytics and torch; "
                "install with: pip install ultralytics"
            )

        module_id, method_id = normalize_record_fields(
            category=config.category,
            method=config.method,
        )
        backend = resolve_backend(module_id, method_id)
        if backend.backend_id != "yolo" or backend.backend_method != "yolo":
            raise ValueError(f"Unsupported object-detection method: {config.method!r}")

        dataset_path = str(
            config.params.get("dataset_path")
            or config.params.get("source_data_path")
            or ""
        ).strip()
        if not dataset_path:
            raise ValueError("YOLO training requires params['dataset_path']")

        task = _normalize_od_task(str(config.params.get("task", "detect")))
        is_classify = task == "classify"
        # Classify uses an ImageFolder root (train/val/<class>/*); the other tasks
        # use a YOLO data.yaml built from labelled images.
        if is_classify:
            data_yaml = None
            data_arg = str(Path(dataset_path).resolve())
        else:
            dialog_classes = [str(name) for name in (config.params.get("classes") or [])]
            data_yaml = _ensure_data_yaml(dataset_path, dialog_classes, write=True)
            data_arg = str(data_yaml)
        epochs = int(config.params.get("epochs", DEFAULT_EPOCHS))
        img_size = int(config.params.get("img_size", DEFAULT_IMG_SIZE))
        default_variant = _TASK_DEFAULTS.get(task, _TASK_DEFAULTS["detect"])[0]
        model_variant = str(config.params.get("model_variant", default_variant))

        model_id = str(config.params.get("model_id") or uuid.uuid4())
        out_dir = self._output_root / model_id
        out_dir.mkdir(parents=True, exist_ok=True)

        from ultralytics import YOLO

        started = time.perf_counter()
        progress(0, f"Loading {model_variant}")

        model = YOLO(_resolve_base_weights(_default_model_weights(model_variant, task=task)))

        def _on_train_epoch_end(trainer) -> None:
            current = int(getattr(trainer, "epoch", 0)) + 1
            pct = min(99, int(100 * current / max(epochs, 1)))
            progress(pct, f"epoch {current}/{epochs}")

        model.add_callback("on_train_epoch_end", _on_train_epoch_end)

        progress(1, f"Starting YOLO {task} training")
        train_kwargs = {
            "data": data_arg,
            "epochs": epochs,
            "imgsz": img_size,
            "project": str(out_dir),
            "name": "train",
            "device": self._device,
            "verbose": False,
        }
        if task != "detect":
            train_kwargs["task"] = task
        model.train(**train_kwargs)

        trainer_box = getattr(model, "trainer", None)
        best_pt = Path(getattr(trainer_box, "best", "") or "")
        if not best_pt.is_file():
            wdir = Path(getattr(trainer_box, "wdir", "") or "")
            candidate = wdir / "best.pt"
            if candidate.is_file():
                best_pt = candidate
        if not best_pt.is_file():
            best_pt = out_dir / "train" / "weights" / "best.pt"
        if not best_pt.is_file():
            raise FileNotFoundError(f"YOLO training did not produce weights at {best_pt}")

        final_weights = out_dir / "weights" / "best.pt"
        final_weights.parent.mkdir(parents=True, exist_ok=True)
        if final_weights.resolve() != best_pt.resolve():
            final_weights.write_bytes(best_pt.read_bytes())

        # Authoritative class names: data.yaml for labelled tasks, the trained
        # model's own names for classify (derived from the ImageFolder subdirs).
        if is_classify:
            names = getattr(model, "names", {}) or {}
            if isinstance(names, dict):
                class_names = [str(names[k]) for k in sorted(names, key=lambda v: int(v))]
            else:
                class_names = [str(n) for n in names]
        else:
            class_names = read_class_names_from_data_yaml(data_yaml)
        if not class_names:
            raise ValueError("Training did not yield any class names")

        metrics_box = getattr(getattr(model, "trainer", None), "metrics", None)
        map50 = float(getattr(metrics_box, "map50", 0.0) or 0.0) if metrics_box else 0.0
        map5095 = float(getattr(metrics_box, "map", 0.0) or 0.0) if metrics_box else 0.0
        # Classify reports top-1 accuracy; surface it in the map50 slot for the UI.
        if is_classify and metrics_box is not None:
            map50 = float(getattr(metrics_box, "top1", 0.0) or 0.0)

        progress(100, "Training complete")
        return TrainResult(
            weights_path=str(final_weights),
            suggested_threshold=float(
                config.params.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
            ),
            num_images=int(config.params.get("num_images", 0)) or len(config.image_paths),
            metrics={
                "trainer": "yolo",
                "method": method_id,
                "category": module_id,
                "mAP50": map50,
                "mAP50-95": map5095,
                "classes": class_names,
                "model_variant": model_variant,
                "task": task,
                "data_yaml": str(data_yaml),
            },
            duration_s=time.perf_counter() - started,
        )

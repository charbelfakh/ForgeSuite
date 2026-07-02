"""Train the tiny shapes classifier behind the Image Classify gallery demo.

Generates a small synthetic circle-vs-square ImageFolder dataset, trains a
``yolo11n-cls`` model on it, copies the weights into ``models/<id>/weights`` and
registers the record in the local model store so the ``image_classify`` example
pipeline can reference it. Like the other model-backed demos, the weights and
manifest entry are local/gitignored.

Run once:  .venv\\Scripts\\python.exe scripts/train_classify_demo.py
"""

from __future__ import annotations

import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.models.presets import default_store, format_model_preset  # noqa: E402
from core.models.records import ModelRecord  # noqa: E402

MODEL_NAME = "CLS_Shapes"
DATASET = ROOT / "data" / "shapes_cls"
SAMPLES_DIR = ROOT / "assets" / "examples"
MODELS_ROOT = ROOT / "models"
CLASSES = ("circle", "square")


def _draw(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Render one 96x96 shape tile with mild jitter so the model has to learn."""
    img = np.full((96, 96, 3), int(rng.integers(225, 246)), dtype=np.uint8)
    cx, cy = int(rng.integers(40, 56)), int(rng.integers(40, 56))
    size = int(rng.integers(26, 36))
    shade = int(rng.integers(20, 70))
    color = (shade, shade, shade)
    if kind == "circle":
        cv2.circle(img, (cx, cy), size, color, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), color, -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _build_dataset() -> None:
    if DATASET.exists():
        shutil.rmtree(DATASET)
    rng = np.random.default_rng(20260630)
    for split, n in (("train", 40), ("val", 12)):
        for kind in CLASSES:
            out = DATASET / split / kind
            out.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                cv2.imwrite(str(out / f"{kind}_{i:03d}.png"), _draw(kind, rng))
    print(f"built dataset at {DATASET.relative_to(ROOT)}")


def _train() -> tuple[str, Path]:
    from ultralytics import YOLO

    model_id = str(uuid.uuid4())
    out_dir = MODELS_ROOT / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    base = ROOT / "assets" / "yolo11n-cls.pt"
    model = YOLO(str(base) if base.is_file() else "yolo11n-cls.pt")
    model.train(
        data=str(DATASET.resolve()),
        epochs=20,
        imgsz=64,
        project=str(out_dir),
        name="train",
        device="cpu",
        verbose=False,
    )
    best = Path(model.trainer.best)
    final = out_dir / "weights" / "best.pt"
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.resolve() != best.resolve():
        final.write_bytes(best.read_bytes())
    top1 = float(getattr(getattr(model.trainer, "metrics", None), "top1", 0.0) or 0.0)
    print(f"trained {MODEL_NAME}: top1={top1:.3f} weights={final.relative_to(ROOT)}")
    return model_id, final


def _register(model_id: str, weights: Path) -> str:
    store = default_store()
    existing = store.find_by_name(MODEL_NAME)
    if existing is not None:
        store.delete(existing.id)
    record = ModelRecord(
        id=model_id,
        name=MODEL_NAME,
        method="yolo",
        category="object_detection",
        created_at=datetime.now(timezone.utc),
        num_train_images=80,
        threshold=0.25,
        weights_path=str(weights),
        source_data_path=str(DATASET / "train"),
        params={"task": "classify", "img_size": 64, "model_variant": "yolo11n-cls",
                "classes": list(CLASSES), "model_id": model_id},
        metrics={"trainer": "yolo", "task": "classify", "classes": list(CLASSES)},
        classes=list(CLASSES),
        is_active=True,
        # Stored as detect (the store only persists detect/obb); classify() bypasses task.
        task="detect",
    )
    store.add(record)
    preset = format_model_preset(record)
    print(f"registered preset: {preset}")
    return preset


def _sample_image() -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    img = np.full((200, 200, 3), 235, dtype=np.uint8)
    cv2.circle(img, (100, 100), 62, (45, 45, 45), -1, cv2.LINE_AA)
    path = SAMPLES_DIR / "classify_shape.png"
    cv2.imwrite(str(path), img)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def main() -> None:
    _build_dataset()
    sample = _sample_image()
    model_id, weights = _train()
    preset = _register(model_id, weights)

    # Sanity-check the trained model classifies the sample tile correctly.
    from core.tools.base import ToolLoadContext
    from core.tools.object_detection_tool import ObjectDetectionTool

    tool = ObjectDetectionTool().load(ToolLoadContext(preset=preset, config={}))
    label, conf = tool.classify(cv2.imread(str(sample), cv2.IMREAD_COLOR))
    print(f"sanity: sample classified as {label!r} ({conf:.3f})")
    print("\nPaste this preset into scripts/build_examples.py CLS_PRESET:")
    print(f'    CLS_PRESET = "{preset}"')


if __name__ == "__main__":
    main()

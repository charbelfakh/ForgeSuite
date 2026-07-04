"""Registry of bundled example pipelines for the one-click Examples gallery.

Each entry points at a committed JSON pipeline under ``examples/``. Some reference
local (gitignored) models/data; :func:`example_available` reports whether an
example's referenced source image exists so the UI can disable missing ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from core.asset_paths import resolve_asset_path

_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@dataclass(frozen=True)
class ExamplePipeline:
    """One curated demo pipeline."""

    example_id: str
    name: str
    description: str
    filename: str
    autorun: bool = True


# Each entry is a single-module demo: one node wired end-to-end so the gallery
# doubles as a hands-on tour. Self-contained demos bake in a synthetic image;
# the model-backed ones reference local (gitignored) models/data.
_EXAMPLES: tuple[ExamplePipeline, ...] = (
    # --- Model-backed (need a trained model on this machine) ---
    ExamplePipeline(
        "anomaly_defect",
        "Anomaly — Defective bottle",
        "PatchCore anomaly model on a broken bottle: red defect heatmap + DEFECT verdict.",
        "anomaly_defect.json",
    ),
    ExamplePipeline(
        "anomaly_pass",
        "Anomaly — Good bottle",
        "Same model on a defect-free bottle: low heatmap + PASS verdict.",
        "anomaly_pass.json",
    ),
    ExamplePipeline(
        "object_detect",
        "Object Detect — YOLO screws",
        "Run a trained YOLO-OBB model, count detections and read the strongest object's pose.",
        "object_detect.json",
    ),
    ExamplePipeline(
        "image_classify",
        "Image Classify — Shape",
        "Classify a whole image with a trained YOLO-cls model (circle vs square) → label + score.",
        "image_classify.json",
    ),
    # --- Detection / measurement modules (self-contained) ---
    ExamplePipeline(
        "blob_count",
        "Blob — Count",
        "Detect and count bright blobs on a bundled image; tweak the threshold live.",
        "blob_count.json",
    ),
    ExamplePipeline(
        "blob_filter",
        "Blob — Filter by size",
        "Detect blobs, then keep only the large ones with a Blob Filter before counting.",
        "blob_filter.json",
    ),
    ExamplePipeline(
        "caliper_distance",
        "Caliper — Distance + calibration",
        "Measure a bar's width between two edges, convert px→mm, and check a tolerance.",
        "caliper_distance.json",
    ),
    ExamplePipeline(
        "caliper_position",
        "Caliper — Edge position",
        "Locate a single edge along a directed scan line and report its position.",
        "caliper_position.json",
    ),
    ExamplePipeline(
        "caliper_angle",
        "Caliper — Angle",
        "Fit two edge lines on an L-corner and measure the angle between them.",
        "caliper_angle.json",
    ),
    ExamplePipeline(
        "circle_fit",
        "Circle Fit — Diameter",
        "Fit the dominant circle (Hough) on a ring and report its diameter.",
        "circle_fit.json",
    ),
    ExamplePipeline(
        "template_match",
        "Template Match — Locate part",
        "Match an ORB template against a scene; output match count and pose.",
        "template_match.json",
    ),
    # --- Text / code readers (self-contained images) ---
    ExamplePipeline(
        "qr_read",
        "QR Code — Read + verify",
        "Decode a QR code and pass/defect on a regex match.",
        "qr_read.json",
    ),
    ExamplePipeline(
        "barcode_read",
        "Barcode — Read + verify",
        "Decode a Code128 barcode and pass/defect on a regex match.",
        "barcode_read.json",
    ),
    ExamplePipeline(
        "ocr_read",
        "OCR — Read printed text",
        "Read printed text via Tesseract and verify it (needs the Tesseract binary installed).",
        "ocr_read.json",
    ),
    # --- Preprocessing modules (image → image) ---
    ExamplePipeline(
        "blur",
        "Preprocess — Blur",
        "Gaussian-smooth a noisy image to suppress speckle before downstream steps.",
        "blur.json",
    ),
    ExamplePipeline(
        "morphology",
        "Preprocess — Morphology",
        "Use an 'open' to erase small specks while keeping the main shape.",
        "morphology.json",
    ),
    ExamplePipeline(
        "threshold_image",
        "Preprocess — Threshold",
        "Binarize a low-contrast image with Otsu's automatic threshold.",
        "threshold_image.json",
    ),
    ExamplePipeline(
        "contrast",
        "Preprocess — Contrast (CLAHE)",
        "Stretch a flat, low-contrast image with adaptive histogram equalization.",
        "contrast.json",
    ),
    ExamplePipeline(
        "color_threshold",
        "Color — Threshold mask",
        "Segment pixels inside an HSV band into a binary mask (isolate the red blob).",
        "color_threshold.json",
    ),
    ExamplePipeline(
        "color_presence",
        "Color — Presence score",
        "Measure the fraction of red pixels and pass/defect on a tolerance band.",
        "color_presence.json",
    ),
    ExamplePipeline(
        "math",
        "Math — Combine scores",
        "Add the red and green coverage fractions into one combined score.",
        "math.json",
    ),
    # --- ROI / fixturing ---
    ExamplePipeline(
        "roi_crop",
        "ROI — Rectangle + Crop",
        "Define a rectangular ROI and crop the image down to it.",
        "roi_crop.json",
    ),
    ExamplePipeline(
        "roi_combine",
        "ROI — Combine two regions",
        "Union a rectangle and a circle ROI, then crop to the combined region.",
        "roi_combine.json",
    ),
    ExamplePipeline(
        "fixture",
        "Fixture — Part-relative ROI",
        "Locate a part by template match, build a fixture from its pose, and crop a ROI that rides along.",
        "fixture.json",
    ),
    ExamplePipeline(
        "fixture_obb",
        "Fixture — OBB screw-aligned ROI",
        "Detect a screw with the YOLO-OBB model, build a fixture from its pose, and crop a ROI that follows the screw's position and angle.",
        "fixture_obb.json",
    ),
)


def examples() -> list[ExamplePipeline]:
    """All curated examples, in display order."""
    return list(_EXAMPLES)


def example_by_id(example_id: str) -> ExamplePipeline | None:
    """Return the example with *example_id*, or None if unknown."""
    for example in _EXAMPLES:
        if example.example_id == example_id:
            return example
    return None


def example_path(example: ExamplePipeline) -> Path:
    return _EXAMPLES_DIR / example.filename


def load_example_dict(example: ExamplePipeline) -> dict:
    """Parse an example pipeline's JSON document."""
    return json.loads(example_path(example).read_text(encoding="utf-8"))


def example_available(example: ExamplePipeline) -> bool:
    """True when the example can actually run on this machine.

    Checks that every referenced source image and template file exists on disk and
    that any model-backed node's preset resolves to a model in the local store, so
    demos that depend on gitignored models/data disable cleanly in the gallery.
    """
    path = example_path(example)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    for node in data.get("nodes", []):
        config = node.get("config", {}) or {}
        node_type = node.get("type")
        if node_type == "SourceImageNode":
            image_path = str(config.get("image_path", "")).strip()
            if image_path and not Path(resolve_asset_path(image_path)).is_file():
                return False
        elif node_type == "TemplateMatchNode":
            template_path = str(config.get("template_path", "")).strip()
            if template_path and not Path(resolve_asset_path(template_path)).is_file():
                return False
        elif node_type in ("ToolInferenceNode", "ObjectDetectNode", "ImageClassifyNode"):
            if not _preset_available(str(config.get("preset", "")).strip()):
                return False
    return True


def _preset_available(preset: str) -> bool:
    """True when a model preset string resolves to a model in the local store."""
    if not preset:
        return False
    try:
        from core.models.presets import resolve_record_for_preset

        return resolve_record_for_preset(preset) is not None
    except Exception:
        return False

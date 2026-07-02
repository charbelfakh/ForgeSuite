"""Author the bundled example pipelines (and their synthetic sample images).

Writes validated pipeline JSON into ``examples/`` plus small generated images into
``assets/examples/``. Re-run after changing the curated demos. Most demos are fully
self-contained (synthetic image baked in); a few are model-backed and reference
local (gitignored) models/data, so they only light up on a machine that has them.

There is roughly one demo per pipeline module, so the Examples gallery doubles as a
hands-on tour: open one, see the module wired end-to-end, tweak its parameters live.

Run:  .venv\\Scripts\\python.exe scripts/build_examples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline.executor import execute  # noqa: E402
from core.pipeline.serialization import (  # noqa: E402
    PIPELINE_VERSION,
    PipelineDocument,
    SerializedEdge,
    SerializedNode,
    build_runtime_graph,
    default_node_config,
    document_to_dict,
)
from core.pipeline.specs import validate_node_connection  # noqa: E402

EXAMPLES_DIR = ROOT / "examples"
SAMPLES_DIR = ROOT / "assets" / "examples"

# ---------------------------------------------------------------------------
# Model-backed demo wiring (references local, gitignored models + data).
# ---------------------------------------------------------------------------
ANOMALY_PRESET = "AD_Patchwork_Bottle|bad40760-de3b-405d-b75d-9661c7e4732e"
ANOMALY_THRESHOLD = 0.5232813501358032
BROKEN_BOTTLE = ROOT / "data" / "mvtec_ad" / "bottle" / "test" / "broken_large" / "000.png"
GOOD_BOTTLE = ROOT / "data" / "mvtec_ad" / "bottle" / "test" / "good" / "000.png"

OBB_PRESET = "OBB_Yolo_Screw|30077c5f-0c4b-4b11-b758-95dd83447b3c"
# Trained + registered by scripts/train_classify_demo.py (re-run it to recreate).
CLS_PRESET = "CLS_Shapes|884d82cb-0740-41f9-8d40-8ece3bdd4792"
SCREW_IMAGE = (
    ROOT / "data" / "screw.v1i.yolov8-obb" / "test" / "images"
    / "screw_10_jpg.rf.01e2cbe4e950d2690e7c78aab8ab1d2d.jpg"
)


# ---------------------------------------------------------------------------
# Authoring helpers
# ---------------------------------------------------------------------------
def _node(node_id: str, node_type: str, x: float, y: float, override: dict | None = None):
    config = {**default_node_config(node_type), **(override or {})}
    return SerializedNode(node_id, node_type, float(x), float(y), config)


def _source(image_path: Path, x: float = 40, y: float = 60):
    return _node("source", "SourceImageNode", x, y,
                 {"source_mode": "file", "image_path": str(image_path)})


def _validate(nodes, edges) -> None:
    by_id = {n.id: n.type for n in nodes}
    for e in edges:
        validate_node_connection(by_id[e.from_node], e.from_port, by_id[e.to_node], e.to_port)


def _write(name: str, nodes, edges) -> None:
    _validate(nodes, edges)
    doc = PipelineDocument(version=PIPELINE_VERSION, nodes=nodes, edges=edges)
    path = EXAMPLES_DIR / f"{name}.json"
    path.write_text(json.dumps(document_to_dict(doc), indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def _save(name: str, img: np.ndarray) -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    path = SAMPLES_DIR / name
    cv2.imwrite(str(path), img)
    return path


# ---------------------------------------------------------------------------
# Synthetic sample images (each tailored to the module that consumes it)
# ---------------------------------------------------------------------------
def _img_blobs() -> Path:
    img = np.full((460, 640, 3), 18, dtype=np.uint8)
    for cx, cy, r in ((150, 230, 60), (330, 150, 50), (460, 300, 70), (520, 120, 40)):
        cv2.circle(img, (cx, cy), r, (225, 225, 225), -1, cv2.LINE_AA)
    return _save("blobs.png", img)


def _img_noisy() -> Path:
    rng = np.random.default_rng(7)
    base = np.full((360, 540, 3), 130, dtype=np.int16)
    cv2.rectangle(base, (140, 90), (400, 270), (60, 60, 60), -1)
    noise = rng.normal(0, 38, base.shape)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return _save("noisy.png", img)


def _img_specks() -> Path:
    rng = np.random.default_rng(3)
    img = np.zeros((360, 540, 3), dtype=np.uint8)
    cv2.rectangle(img, (160, 110), (380, 250), (255, 255, 255), -1)
    # scatter small white specks (noise that morphology "open" should clear)
    for _ in range(220):
        x, y = int(rng.integers(0, 540)), int(rng.integers(0, 360))
        cv2.circle(img, (x, y), int(rng.integers(1, 3)), (255, 255, 255), -1)
    return _save("specks.png", img)


def _img_lowcontrast() -> Path:
    # narrow intensity band (110..150): hard to see until contrast is stretched
    img = np.full((360, 540, 3), 118, dtype=np.uint8)
    cv2.circle(img, (200, 180), 80, (140, 140, 140), -1)
    cv2.rectangle(img, (320, 120), (470, 250), (132, 132, 132), -1)
    return _save("lowcontrast.png", img)


def _img_color() -> Path:
    img = np.full((360, 540, 3), 90, dtype=np.uint8)  # neutral grey field
    cv2.circle(img, (180, 180), 90, (40, 40, 210), -1)   # red blob (BGR)
    cv2.rectangle(img, (340, 110), (470, 250), (60, 180, 60), -1)  # green block
    return _save("color.png", img)


def _img_gauge() -> Path:
    # white field with one dark vertical bar -> two clean vertical edges
    img = np.full((300, 600, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (210, 40), (390, 260), (40, 40, 40), -1)
    return _save("gauge.png", img)


def _img_corner() -> Path:
    # black L-corner on white: a horizontal arm + a vertical arm (~90 deg apart)
    img = np.full((360, 540, 3), 240, dtype=np.uint8)
    cv2.rectangle(img, (60, 70), (470, 130), (30, 30, 30), -1)    # horizontal arm
    cv2.rectangle(img, (60, 70), (130, 300), (30, 30, 30), -1)    # vertical arm
    return _save("corner.png", img)


def _img_disc() -> Path:
    img = np.full((420, 420, 3), 235, dtype=np.uint8)
    cv2.circle(img, (210, 210), 130, (40, 40, 40), 6, cv2.LINE_AA)
    return _save("disc.png", img)


def _img_qr() -> Path:
    import qrcode

    qr = qrcode.QRCode(box_size=8, border=4)
    qr.add_data("FORGESTATION-OK")
    qr.make(fit=True)
    pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return _save("qrcode.png", img)


def _img_barcode() -> Path:
    import barcode
    from barcode.writer import ImageWriter

    code = barcode.get("code128", "FS-1024", writer=ImageWriter())
    buf = code.render(writer_options={"module_height": 12.0, "quiet_zone": 4.0})
    img = cv2.cvtColor(np.array(buf.convert("RGB")), cv2.COLOR_RGB2BGR)
    return _save("barcode.png", img)


def _img_text() -> Path:
    img = np.full((200, 560, 3), 245, dtype=np.uint8)
    cv2.putText(img, "FORGE 2026", (30, 120), cv2.FONT_HERSHEY_SIMPLEX,
                2.2, (20, 20, 20), 5, cv2.LINE_AA)
    return _save("text.png", img)


def _img_classify_shape() -> Path:
    img = np.full((200, 200, 3), 235, dtype=np.uint8)
    cv2.circle(img, (100, 100), 62, (45, 45, 45), -1, cv2.LINE_AA)
    return _save("classify_shape.png", img)


def _img_template() -> tuple[Path, Path]:
    # textured patch (rich ORB features) dropped into a larger scene
    rng = np.random.default_rng(11)
    patch = rng.integers(0, 256, size=(120, 120, 3), dtype=np.uint8)
    patch = cv2.GaussianBlur(patch, (3, 3), 0)
    scene = np.full((420, 620, 3), 200, dtype=np.uint8)
    scene[150:270, 360:480] = patch
    template_path = _save("template_patch.png", patch)
    scene_path = _save("template_scene.png", scene)
    return scene_path, template_path


# ---------------------------------------------------------------------------
# Demo pipeline builders
# ---------------------------------------------------------------------------
def _anomaly(name: str, image_path: Path) -> None:
    nodes = [
        _source(image_path),
        _node("anomaly", "ToolInferenceNode", 320, 60,
              {"tool": "AnomalyDetection", "preset": ANOMALY_PRESET}),
        _node("limit", "ConstantThresholdNode", 320, 280, {"threshold": ANOMALY_THRESHOLD}),
        _node("verdict", "ThresholdVerdictNode", 600, 160, {"threshold": ANOMALY_THRESHOLD}),
        _node("heatmap", "HeatmapOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "anomaly", "image"),
        SerializedEdge("anomaly", "score", "verdict", "score"),
        SerializedEdge("limit", "threshold", "verdict", "threshold"),
        SerializedEdge("anomaly", "heatmap", "heatmap", "heatmap"),
    ]
    _write(name, nodes, edges)


def _blob_count(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("blob", "BlobDetectNode", 320, 60, {}),
        _node("count", "CountVerdictNode", 600, 160,
              {"expected": 4, "mode": "min", "max_expected": 4}),
        _node("display", "DisplayOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "blob", "image"),
        SerializedEdge("blob", "blob_list", "display", "value"),
        SerializedEdge("blob", "count", "count", "count"),
    ]
    _write("blob_count", nodes, edges)


def _blob_filter(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("blob", "BlobDetectNode", 300, 60, {}),
        _node("filter", "BlobFilterNode", 540, 60,
              {"min_area": 9000, "max_area": 10_000_000,
               "min_circularity": 0.0, "max_circularity": 1.0}),
        _node("out", "BlobOverlayOutputNode", 780, 40, {}),
        _node("count", "CountVerdictNode", 780, 200,
              {"expected": 1, "mode": "min", "max_expected": 4}),
    ]
    edges = [
        SerializedEdge("source", "image", "blob", "image"),
        SerializedEdge("blob", "blob_list", "filter", "blob_list"),
        SerializedEdge("filter", "blob_list", "out", "blob_list"),
        SerializedEdge("filter", "count", "count", "count"),
    ]
    _write("blob_filter", nodes, edges)


def _blur(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("blur", "BlurNode", 320, 60, {"method": "gaussian", "ksize": 7}),
        _node("display", "DisplayOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "blur", "image"),
        SerializedEdge("blur", "image", "display", "value"),
    ]
    _write("blur", nodes, edges)


def _morphology(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("morph", "MorphologyNode", 320, 60, {"op": "open", "ksize": 5, "iterations": 1}),
        _node("display", "DisplayOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "morph", "image"),
        SerializedEdge("morph", "image", "display", "value"),
    ]
    _write("morphology", nodes, edges)


def _threshold_image(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("thresh", "ThresholdImageNode", 320, 60, {"method": "otsu"}),
        _node("display", "DisplayOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "thresh", "image"),
        SerializedEdge("thresh", "image", "display", "value"),
    ]
    _write("threshold_image", nodes, edges)


def _contrast(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("contrast", "ContrastNode", 320, 60, {"mode": "clahe", "clip_limit": 3.0}),
        _node("display", "DisplayOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "contrast", "image"),
        SerializedEdge("contrast", "image", "display", "value"),
    ]
    _write("contrast", nodes, edges)


def _color_threshold(sample: Path) -> None:
    # isolate the red blob (HSV hue wraps, so use a high+low compatible band)
    nodes = [
        _source(sample),
        _node("color", "ColorThresholdNode", 320, 60,
              {"h_low": 0, "s_low": 120, "v_low": 80, "h_high": 12, "s_high": 255, "v_high": 255}),
        _node("display", "DisplayOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "color", "image"),
        SerializedEdge("color", "image", "display", "value"),
    ]
    _write("color_threshold", nodes, edges)


def _color_presence(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("color", "ColorPresenceNode", 320, 60,
              {"h_low": 0, "s_low": 120, "v_low": 80, "h_high": 12, "s_high": 255, "v_high": 255}),
        _node("verdict", "ToleranceVerdictNode", 600, 160,
              {"nominal": 0.08, "tolerance": 0.08}),
        _node("display", "DisplayOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "color", "image"),
        SerializedEdge("color", "score", "verdict", "score"),
        SerializedEdge("color", "score", "display", "value"),
    ]
    _write("color_presence", nodes, edges)


def _math(sample: Path) -> None:
    # add the red and green coverage fractions, then show the combined score
    nodes = [
        _source(sample),
        _node("red", "ColorPresenceNode", 300, 40,
              {"h_low": 0, "s_low": 120, "v_low": 80, "h_high": 12, "s_high": 255, "v_high": 255}),
        _node("green", "ColorPresenceNode", 300, 220,
              {"h_low": 40, "s_low": 80, "v_low": 60, "h_high": 85, "s_high": 255, "v_high": 255}),
        _node("math", "MathNode", 560, 130, {"op": "add"}),
        _node("display", "DisplayOutputNode", 800, 130, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "red", "image"),
        SerializedEdge("source", "image", "green", "image"),
        SerializedEdge("red", "score", "math", "a"),
        SerializedEdge("green", "score", "math", "b"),
        SerializedEdge("math", "score", "display", "value"),
    ]
    _write("math", nodes, edges)


def _caliper_distance(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("caliper", "CaliperDistanceNode", 320, 60,
              {"x1": 0.1, "y1": 0.5, "x2": 0.9, "y2": 0.5,
               "band_width": 11, "edge_select": "outer", "polarity": "any",
               "min_strength": 10.0}),
        _node("calib", "CalibrationConstantNode", 320, 280, {"mm_per_px": 0.05}),
        _node("convert", "CalibrateMeasurementNode", 580, 120, {}),
        _node("verdict", "ToleranceVerdictNode", 840, 220,
              {"nominal": 9.0, "tolerance": 1.5}),
        _node("out", "CaliperMeasurementOutputNode", 840, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "caliper", "image"),
        SerializedEdge("caliper", "measurement", "convert", "measurement"),
        SerializedEdge("calib", "calibration", "convert", "calibration"),
        SerializedEdge("convert", "measurement", "out", "measurement"),
        SerializedEdge("convert", "value", "verdict", "score"),
    ]
    _write("caliper_distance", nodes, edges)


def _caliper_position(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("caliper", "CaliperPositionNode", 320, 60,
              {"x1": 0.1, "y1": 0.5, "x2": 0.9, "y2": 0.5,
               "band_width": 11, "edge_select": "first", "polarity": "any",
               "min_strength": 10.0}),
        _node("out", "CaliperMeasurementOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "caliper", "image"),
        SerializedEdge("caliper", "measurement", "out", "measurement"),
    ]
    _write("caliper_position", nodes, edges)


def _caliper_angle(sample: Path) -> None:
    # band 1 scans down across the horizontal arm; band 2 scans right across the vertical arm
    nodes = [
        _source(sample),
        _node("caliper", "CaliperAngleNode", 320, 60,
              {"x1": 0.45, "y1": 0.05, "x2": 0.45, "y2": 0.5, "band_width": 80,
               "mode": "two_line",
               "r2_x1": 0.3, "r2_y1": 0.75, "r2_x2": 0.95, "r2_y2": 0.75,
               "reference_angle_deg": 0.0, "angle_convention": "acute",
               "min_edge_points": 10}),
        _node("out", "CaliperMeasurementOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "caliper", "image"),
        SerializedEdge("caliper", "measurement", "out", "measurement"),
    ]
    _write("caliper_angle", nodes, edges)


def _circle_fit(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("circle", "CircleFitNode", 320, 60,
              {"min_radius_frac": 0.1, "max_radius_frac": 0.6}),
        _node("out", "CaliperMeasurementOutputNode", 600, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "circle", "image"),
        SerializedEdge("circle", "measurement", "out", "measurement"),
    ]
    _write("circle_fit", nodes, edges)


def _roi_crop(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("roi", "RoiRectangleNode", 300, 220,
              {"center_x": 0.45, "center_y": 0.45, "width": 0.4, "height": 0.5}),
        _node("crop", "CropNode", 560, 60, {}),
        _node("display", "DisplayOutputNode", 800, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "crop", "image"),
        SerializedEdge("source", "image", "roi", "image"),
        SerializedEdge("roi", "roi", "crop", "roi"),
        SerializedEdge("crop", "image", "display", "value"),
    ]
    _write("roi_crop", nodes, edges)


def _roi_combine(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("roi_a", "RoiRectangleNode", 300, 200,
              {"center_x": 0.35, "center_y": 0.5, "width": 0.5, "height": 0.6}),
        _node("roi_b", "RoiCircleNode", 300, 400,
              {"center_x": 0.55, "center_y": 0.5, "radius": 0.3}),
        _node("combine", "RoiCombineNode", 540, 300, {"mode": "union"}),
        _node("crop", "CropNode", 780, 60, {}),
        _node("display", "DisplayOutputNode", 1020, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "roi_a", "image"),
        SerializedEdge("source", "image", "roi_b", "image"),
        SerializedEdge("roi_a", "roi", "combine", "roi_a"),
        SerializedEdge("roi_b", "roi", "combine", "roi_b"),
        SerializedEdge("source", "image", "crop", "image"),
        SerializedEdge("combine", "roi", "crop", "roi"),
        SerializedEdge("crop", "image", "display", "value"),
    ]
    _write("roi_combine", nodes, edges)


def _qr_read(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("qr", "QrCodeReadNode", 320, 60, {}),
        _node("verdict", "TextMatchVerdictNode", 600, 200,
              {"pattern": "FORGESTATION", "match_mode": "any"}),
        _node("out", "TextOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "qr", "image"),
        SerializedEdge("qr", "text_list", "out", "text_list"),
        SerializedEdge("qr", "text_list", "verdict", "text_list"),
    ]
    _write("qr_read", nodes, edges)


def _barcode_read(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("barcode", "BarcodeReadNode", 320, 60, {}),
        _node("verdict", "TextMatchVerdictNode", 600, 200,
              {"pattern": "FS-", "match_mode": "any"}),
        _node("out", "TextOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "barcode", "image"),
        SerializedEdge("barcode", "text_list", "out", "text_list"),
        SerializedEdge("barcode", "text_list", "verdict", "text_list"),
    ]
    _write("barcode_read", nodes, edges)


def _ocr_read(sample: Path) -> None:
    # Needs the Tesseract binary on PATH at run time; module still demonstrates wiring.
    nodes = [
        _source(sample),
        _node("ocr", "OcrReadNode", 320, 60, {}),
        _node("verdict", "TextMatchVerdictNode", 600, 200,
              {"pattern": "FORGE", "match_mode": "any"}),
        _node("out", "TextOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "ocr", "image"),
        SerializedEdge("ocr", "text_list", "out", "text_list"),
        SerializedEdge("ocr", "text_list", "verdict", "text_list"),
    ]
    _write("ocr_read", nodes, edges)


def _template_match(scene: Path, template: Path) -> None:
    nodes = [
        _source(scene),
        _node("match", "TemplateMatchNode", 320, 60,
              {"template_path": str(template), "detector": "orb",
               "ratio_threshold": 0.75, "min_inliers": 4, "max_matches": 10}),
        _node("count", "CountVerdictNode", 600, 200,
              {"expected": 1, "mode": "min", "max_expected": 1}),
        _node("pose", "PoseOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "match", "image"),
        SerializedEdge("match", "count", "count", "count"),
        SerializedEdge("match", "pose", "pose", "pose"),
    ]
    _write("template_match", nodes, edges)


def _object_detect(sample: Path) -> None:
    nodes = [
        _source(sample),
        _node("detect", "ObjectDetectNode", 320, 60,
              {"tool": "ObjectDetection", "preset": OBB_PRESET}),
        _node("count", "CountVerdictNode", 600, 200,
              {"expected": 1, "mode": "min", "max_expected": 100}),
        _node("pose", "PoseOutputNode", 600, 40, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "detect", "image"),
        SerializedEdge("detect", "count", "count", "count"),
        SerializedEdge("detect", "pose", "pose", "pose"),
    ]
    _write("object_detect", nodes, edges)


def _image_classify(sample: Path) -> None:
    # Classifier confidence isn't an anomaly score, so this demo just surfaces the
    # predicted label + top-1 confidence rather than forcing a threshold verdict.
    nodes = [
        _source(sample),
        _node("classify", "ImageClassifyNode", 320, 60,
              {"tool": "ObjectDetection", "preset": CLS_PRESET}),
        _node("score", "ScoreOutputNode", 600, 40, {}),
        _node("label", "DisplayOutputNode", 600, 140, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "classify", "image"),
        SerializedEdge("classify", "score", "score", "score"),
        SerializedEdge("classify", "label", "label", "value"),
    ]
    _write("image_classify", nodes, edges)


def _fixture(scene: Path, template: Path) -> None:
    # Locate the part with template match, build a fixture from its pose, then
    # crop a fixture-relative ROI that rides along with the part.
    nodes = [
        _source(scene),
        _node("match", "TemplateMatchNode", 300, 60,
              {"template_path": str(template), "detector": "orb",
               "ratio_threshold": 0.75, "min_inliers": 4, "max_matches": 1}),
        _node("fixture", "FixtureNode", 540, 60, {}),
        _node("roi", "RoiRectangleNode", 540, 260,
              {"center_x": 0.62, "center_y": 0.47, "width": 0.25, "height": 0.35}),
        _node("crop", "CropNode", 800, 60, {}),
        _node("display", "DisplayOutputNode", 1040, 60, {}),
    ]
    edges = [
        SerializedEdge("source", "image", "match", "image"),
        SerializedEdge("match", "pose", "fixture", "pose"),
        SerializedEdge("source", "image", "roi", "image"),
        SerializedEdge("fixture", "fixture", "roi", "fixture"),
        SerializedEdge("source", "image", "crop", "image"),
        SerializedEdge("roi", "roi", "crop", "roi"),
        SerializedEdge("crop", "image", "display", "value"),
    ]
    _write("fixture", nodes, edges)


# ---------------------------------------------------------------------------
# Self-contained demos to smoke-test after authoring (no external model needed)
# ---------------------------------------------------------------------------
_SELF_CONTAINED = (
    "blob_count", "blob_filter", "blur", "morphology", "threshold_image",
    "contrast", "color_threshold", "color_presence", "math",
    "caliper_distance", "caliper_position", "caliper_angle", "circle_fit",
    "roi_crop", "roi_combine", "qr_read", "barcode_read", "template_match",
)


def _smoke_test() -> None:
    """Execute every self-contained demo so authoring mistakes surface immediately."""
    from core.pipeline.serialization import document_from_dict

    print("\n=== smoke test (self-contained demos) ===")
    failures = 0
    for name in _SELF_CONTAINED:
        doc = document_from_dict(json.loads((EXAMPLES_DIR / f"{name}.json").read_text("utf-8")))
        images: dict[str, np.ndarray] = {}
        for node in doc.nodes:
            if node.type == "SourceImageNode":
                img = cv2.imread(node.config["image_path"], cv2.IMREAD_COLOR)
                if img is None:
                    raise SystemExit(f"{name}: cannot read {node.config['image_path']}")
                images[node.id] = img
        graph = build_runtime_graph(doc, source_images=images)
        result = execute(graph)
        bad = sorted(result.failed_nodes)
        status = "OK " if not bad else "FAIL"
        if bad:
            failures += 1
        print(f"  {status} {name}{'  failed=' + str(bad) if bad else ''}")
    print(f"=== {failures} failing demo(s) ===")


def main() -> None:
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    blobs = _img_blobs()
    color = _img_color()
    scene, template = _img_template()

    # Model-backed demos (reference local, gitignored models + data).
    _anomaly("anomaly_defect", BROKEN_BOTTLE)
    _anomaly("anomaly_pass", GOOD_BOTTLE)
    _object_detect(SCREW_IMAGE)
    _image_classify(_img_classify_shape())

    # Self-contained, one per module.
    _blob_count(blobs)
    _blob_filter(blobs)
    _blur(_img_noisy())
    _morphology(_img_specks())
    _threshold_image(_img_lowcontrast())
    _contrast(_img_lowcontrast())
    _color_threshold(color)
    _color_presence(color)
    _math(color)
    _caliper_distance(_img_gauge())
    _caliper_position(_img_gauge())
    _caliper_angle(_img_corner())
    _circle_fit(_img_disc())
    _roi_crop(color)
    _roi_combine(color)
    _qr_read(_img_qr())
    _barcode_read(_img_barcode())
    _ocr_read(_img_text())
    _template_match(scene, template)
    _fixture(scene, template)

    _smoke_test()
    print("done")


if __name__ == "__main__":
    main()

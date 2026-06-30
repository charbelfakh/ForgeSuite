# ForgeStation

Desktop app for building and running **2D industrial visual-inspection pipelines**. Drag modules onto a node graph, wire typed ports, run inference, and inspect results in a live preview panel — no scripting required.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Screenshots

![Object detection (YOLO-OBB) with directional pose](docs/object_detection.png)

![Caliper edge measurement overlay](docs/caliper.png)

![Anomaly detection heatmap + score](docs/anomaly_detection.png)

![Pipeline editor — source image (screw)](docs/screw_source.png)

![Anomaly detection pipeline — bottle top defect](docs/bottle_anomaly_source.png)

## What you get

- **Pipeline tab** — visual DAG editor with module palette, per-node run, live preview, undo/redo, save/load JSON pipelines, and a result panel (heatmaps, overlays, scores, measurements).
- **Models tab** — train and manage models (anomaly detection + object detection), set active weights per module/method, background training with progress.
- **Help tab** — in-app reference for modules and categories, with hover help on the canvas.
- **Five inspection tools** — anomaly detection, object detection, blob analysis, caliper edge measurement, and template matching (see below).
- **ROI workflow** — separate Crop + shape ROI modules (rectangle, circle, free-hand), combine/intersect masks, inner/outer keep rules, interactive pickers.
- **595-test suite** — Qt-free core logic plus UI/VM tests; optional-deps tests skip cleanly.

## Features

### Anomaly detection
ForgeVision-backed PatchCore and autoencoder models. Score + heatmap outputs, threshold verdicts. Wire a **Crop** node to an **ROI** definition (rectangle, circle, or free-hand) for region masking. Requires the optional ForgeVision sibling package (`pip install -e "../forgevision"`) for real training/inference.

### ROI & cropping
Dedicated **ROI** palette section:
- **ROI Rectangle** — rotatable rect with local axes; **ROI Circle** — radius + rotation axes; **ROI Free-hand** — closed polygon
- **ROI Combine** — merge two wired ROIs (union or intersection) using each part's **inner/outer** keep rule (e.g. inside square ∩ outside circle)
- **Crop** — applies a wired `roi` config to an `image` input

Interactive pickers on the wired source image; legacy `CropRoiNode` graphs auto-migrate on load.

### Object detection & classification
YOLO via Ultralytics with oriented bounding boxes and **directional pose** refinement (`direction_resolver` width heuristic). Detection overlays with class, confidence, and heading arrow. Supports detect, OBB, and **segmentation** tasks (mask polygons), plus an **Image Classify** node for whole-image YOLO-cls labels.

### Text / OCR
Read 1-D **barcodes**, **QR codes**, and printed text (**OCR**) from an image (optional `pyzbar` / `pytesseract` backends, dummy fallback otherwise). **Text Match Verdict** applies a regex (any/all/none) to recovered text; **Text Output** taps the results.

### Blob analysis
Connected-component detection and filtering (OpenCV). Chain Blob Detect → Blob Filter → Blob Output for area/aspect-based QA checks. No model training — parameter-driven.

### Template matching
ORB feature-based matching for **flat, textured parts**. Crop a pattern from the wired source image (rectangle or free-hand polygon), and the matcher locates instances in the scene via descriptor matching + RANSAC homography — recovering position, rotation, and scale. Outputs a `match_list`, a `count`, and the best-match `pose`. Model-less and parameter-driven (no training). Scoped to flat textured surfaces; low-texture or 3-D/occluded parts are out of scope.

### Preprocessing & color
Condition images before inspection (all OpenCV, no training): **Blur** (Gaussian/median), **Morphology** (erode/dilate/open/close), **Threshold Image** (binary/inverse/Otsu/adaptive), and **Contrast** (linear/gamma/CLAHE). **Color** tools add HSV segmentation: **Color Threshold** (band → mask) and **Color Presence** (% area in band → score) for color verification and presence checks.

### Fixture (alignment)
**Fixture** rectifies the image onto a reference frame using a located **pose** (e.g. from Template Match), so a part that isn't perfectly placed is aligned before fixed downstream ROIs/tools run — the classic machine-vision fixturing stage.

### Geometry
**Circle Fit** locates the dominant circle (Hough) and reports a **diameter** measurement, feeding the same Tolerance verdict and px→mm calibration path as the caliper.

### Math & count verdicts
**Math** combines two scalar scores (add/sub/mul/div/min/max); **Count Verdict** compares a `count` (from detection/blob/template) against an expected quantity (exact/min/range).

### Caliper / edge measurement
Model-less edge measurement along interactive scan bands:
- **Distance** — edge-to-edge along a directed scan line
- **Angle** — line fit in a measurement band
- **Position** — single edge location along a scan

Tolerance verdict node compares measurements against limits. Optional **sub-pixel** edge refinement (parabolic interpolation, off by default) and optional **px→mm calibration** via a Calibration + Calibrate Measurement node pair (pixels remain the default when no calibration is wired).

## Architecture

```
main.py
├── Pipeline tab  (node graph editor + result preview)
├── Models tab    (train / activate ML models)
└── Help tab      (module/category reference)

core/   Qt-free — pipeline executor, tools, caliper, blob, models, export
ui/     PySide6 views + ViewModels (MVVM); QThread workers for runs & training
```

| Layer | Role |
|-------|------|
| `core/pipeline/` | DAG graph, node specs, executor, JSON serialization |
| `core/tools/` | Tool adapters (ForgeVision, YOLO, blob, caliper, dummy) |
| `core/models/` | Manifest store, training dispatch, active-model resolver |
| `core/caliper.py` | Distance / angle / position measurement |
| `core/roi.py` | ROI types, mask/crop, combine, overlays |
| `ui/viewmodels/` | Pipeline, models tab, and main-window orchestration |
| `ui/pipeline/` | Canvas, properties, zone pickers, overlays |
| `ui/assets.py` | Bundled icon/logo path resolution (dev + frozen) |

**Design principles:** business logic in `core/` (no Qt imports); lazy optional imports for ForgeVision/torch and Ultralytics; pipeline edges stored output→input; one active model per `module::method` key.

See [PROJECT_STATE.md](PROJECT_STATE.md) for the full handoff document (node types, port kinds, file map, conventions).

## Pipeline modules

Palette sections in the editor:

| Section | Modules |
|---------|---------|
| General | Source Image, Crop, Constant Threshold |
| Preprocessing | Blur, Morphology, Threshold Image, Contrast |
| Color | Color Threshold, Color Presence |
| ROI | ROI Rectangle, ROI Circle, ROI Free-hand, ROI Combine |
| Fixture | Fixture (pose-based alignment) |
| Anomaly Detection | Anomaly Detection |
| Verdicts | Threshold Verdict, Count Verdict, Math, Combine Verdicts |
| Outputs | Display Output, Score, Heatmap, Blob, Measurement, Pose |
| Edge Measurement | Caliper Distance, Caliper Angle, Caliper Position, Calibration, Calibrate Measurement, Tolerance Verdict |
| Geometry | Circle Fit |
| Blob Analysis | Blob Detect, Blob Filter |
| Template Matching | Template Match |
| Object Detection | Object Detect, Image Classify |
| Text / OCR | Barcode Read, QR Code Read, Printed Text (OCR), Text Match Verdict, Text Output |

## Quick start

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

Optional backends (install only when needed):

```powershell
pip install -e "..\forgevision"    # anomaly training/inference (sibling repo)
pip install -r requirements-dev.txt  # ultralytics for YOLO training + pyinstaller
```

The app **launches without** ForgeVision or Ultralytics — those backends activate when installed and a model is trained/loaded.

Logs: `./logs/forgestation.log`

## Local data & weights (not in git)

These paths are **gitignored** — place files locally after clone:

| Path | Purpose |
|------|---------|
| `data/` | Training images (e.g. MVTec AD: `data/<category>/train/good`, `test/`) |
| `datasets/` | Extra dataset exports (Roboflow, DOTA, etc.) |
| `models/` | Trained weights (`.pth`, `.pt`) and `manifest.json` |
| `*.pt` (repo root) | Downloaded YOLO base weights for object-detection training |
| `runs/` | Ultralytics training run output |
| `thresholds.json` | Active threshold overrides per module::method |

## Tests

```powershell
pip install -r requirements.txt
python -m pytest
```

**595 tests** (`pytest.ini` sets `pythonpath = .`). Skip count depends on optional backends: ForgeVision, Ultralytics, reportlab (PDF/CSV reports), and OCR/barcode engines (pyzbar/pytesseract) all skip cleanly when absent.

## Build (optional)

```powershell
pip install -r requirements-dev.txt
python scripts/make_ico.py          # generates assets/forgestation.ico (Windows exe icon)
pyinstaller forgestation.spec
```

Output: `dist\ForgeStation.exe`. Trained weights under a local `models/` folder are **bundled into the build** when present (they land under the frozen bundle and resolve via `core.models.locations.weights_search_base_dirs`); the step is skipped silently when `models/` is absent. App icons/logos live in `assets/` (`forgestation_mark_only.png`, `forgestation_app_icon.png`, `forgestation_favicon.png`, `forgestation_lockup.png`).

## Status & limitations

**What is validated in tests**

| Area | Test coverage |
|------|----------------|
| Blob analysis | Synthetic images (`tests/test_blob_analysis.py`) |
| Caliper (distance / angle / position) | Synthetic edge/step images (`tests/test_caliper.py`, `tests/test_measurement_overlay.py`, `tests/test_caliper_zones.py`) |
| Object detection | Synthetic geometry + mocked YOLO; full Ultralytics tests when installed |
| Anomaly (ForgeVision) | Unit tests use `DummyTool` / mocks; live FV tests skip when absent |
| ROI / crop / combine | `tests/test_roi.py`, pipeline + caliper tests with ROI wiring |
| Template matching | Synthetic textured fixtures (`tests/test_template_matching.py`, `tests/test_template_ui.py`) |
| Preprocessing / color / geometry / fixture | `tests/test_preprocess.py`, `test_color_tools.py`, `test_geometry.py`, `test_fixture.py`, `test_modules_expansion_nodes.py` |
| UI / pipeline / VMs | Qt tests; ViewModel tests use temp dirs |

**Caliper** — pixel-resolution edges by default, with optional parabolic **sub-pixel** refinement; measurements in **px**/**deg**, or **mm** when a calibration is wired (Calibration → Calibrate Measurement). Calibration is linear/isotropic (single mm-per-px factor; no lens-distortion correction).

**Object detection / OBB** — heading via width heuristic; limited real-image validation in-repo.

**ForgeVision** — external sibling package, not vendored; lazy imports; `DummyTrainer` fallback without it.

**Template matching** — ORB + RANSAC homography; scoped to flat textured parts; synthetic-fixture tests only (`tests/test_template_matching.py`, `tests/test_template_ui.py`); no real-part validation in-repo.

**Platform** — primary dev target is Windows; PySide6 + OpenCV are cross-platform.

## License

MIT — see [LICENSE](LICENSE).

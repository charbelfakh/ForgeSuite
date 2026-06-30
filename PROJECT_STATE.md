# ForgeStation — Project State

> Handoff document for AI assistants. Last updated: 2026-06-30.

## What this is

**ForgeStation** is a PySide6 desktop app for **2D industrial visual inspection**. Users build node-based **pipelines** (drag-and-drop DAG editor), train and manage ML models on a **Models** tab, and run inference through five shipped inspection tools:

1. **Anomaly detection** — ForgeVision PatchCore / autoencoder (optional sibling repo `../forgevision`)
2. **Object detection** — YOLO via Ultralytics, with OBB heading refinement
3. **Blob analysis** — connected-component detect + filter (OpenCV, no training)
4. **Caliper / edge measurement** — distance, angle, and position along scan bands (OpenCV, pixel resolution)
5. **Template matching** — ORB + RANSAC homography for flat textured parts (OpenCV, no training)

Target users: manufacturing / QA engineers configuring inspection workflows without writing code.

**License:** MIT (`LICENSE`). **Public docs:** `README.md`, `docs/` screenshots.

---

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
pip install -e "..\forgevision"       # anomaly training/inference
pip install -r requirements-dev.txt   # ultralytics + pyinstaller
```

- **Tests:** `python -m pytest` → **593 passed**, **2 skipped** (optional-backend integration: ForgeVision, Ultralytics, reportlab, OCR/barcode engines)
- **Build:** `python scripts/make_ico.py` then `pyinstaller forgestation.spec` → `dist\ForgeStation.exe`
- **Logs:** `./logs/forgestation.log`

---

## Architecture (layering)

```
main.py
├── Pipeline tab  → ui/pipeline/pipeline_window.py
│   ├── Canvas    → ui/pipeline/canvas.py (QGraphicsScene/View, palette sections)
│   ├── Runner    → ui/pipeline/runner.py + ui/workers.py (QThread)
│   ├── Properties→ ui/pipeline/node_properties.py (+ ROI / caliper / template pickers)
│   └── ViewModels→ ui/viewmodels/pipeline_vm.py, pipeline_result.py
├── Models tab    → ui/models_tab.py + ui/training_worker.py (QThread)
│                   ui/viewmodels/models_tab_vm.py
└── Help tab      → ui/help_tab.py (module/category reference; core/help_content.py)

core/             → Qt-free logic (testable without PySide6)
├── pipeline/     → graph, specs, executor, serialization, topology
├── models/       → manifest store, training, presets, resolver
├── tools/        → ForgeVision, YOLO, blob, caliper, dummy adapters
├── caliper.py    → distance / angle / position measurement
├── roi.py        → ROI config, mask/crop, combine, overlays (Qt-free)
├── blob_analysis.py
├── preprocess.py   → blur / morphology / threshold / contrast (image conditioning)
├── color_tools.py  → HSV color mask + presence fraction
├── geometry.py     → circle fitting (diameter measurement)
├── fixture.py      → pose-based image alignment / fixturing
├── text_reading.py → OCR / barcode (lazy pyzbar / pytesseract + Dummy)
├── object_detection.py
├── template_matching.py   → ORB + RANSAC homography (flat textured parts)
├── thresholds.py → thresholds.json read/write
└── export.py     → heatmap colorization, PDF report helpers

ui/theme.py       → global Fusion dark theme + pipeline canvas colors
ui/assets.py      → asset_path() + app_window_icon() (dev + PyInstaller _MEIPASS)
assets/           → forgestation_*.png logos + forgestation.ico (exe icon)
```

**Design rules in practice:**
- Business logic stays in `core/` (no Qt imports).
- ForgeVision / PyTorch imports only in `core/tools/forgevision_trainer.py` and `core/tools/forgevision_tool.py`.
- Ultralytics imports lazy inside `core/tools/yolo_trainer.py` / `object_detection_tool.py`.
- UI uses QThread workers for training, model loading, and pipeline runs.
- Pipeline documents are JSON-serializable (`core/pipeline/serialization.py`).
- MVVM: ViewModels in `ui/viewmodels/` orchestrate runs; views stay thin.

---

## UI tabs

### Pipeline tab
- Left **Modules palette** (sections below): drag node types onto canvas.
- Center **canvas**: nodes, typed ports, edges, per-node ▶ run, double-click properties.
- Right **result panel**: heatmap / image / overlays / text from tapped output nodes.
- Toolbar: Run Pipeline, Save/Load pipeline JSON.
- **Connections:** drag from any port (input or output); edges stored canonically as **output → input**. Each input port accepts **at most one wire** (no fan-in).
- **Zone pickers:** interactive ROI shape editor (`ui/roi_shape_viewer.py`, `roi_picker_dialog.py`), caliper scan bands (`caliper_picker_dialog.py`).
- **Theme:** dark industrial palette (slate + forge-orange accent) via `ui/theme.py`.

### Models tab
- Table of trained models (Name, Module, Method, Trained, # Images, Threshold, Active).
- Actions: Train New, Retrain, Set Active, Delete.
- Training runs on background thread with inline progress bar.
- **Trainable modules:** `anomaly_detection` (patchwork | autoencoder), `object_detection` (yolo).
- **Non-trainable modules in registry:** `blob_analysis`, `template_matching` (config-driven, no training).

**Train Model dialog field order:**
1. Name (unique, case-insensitive)
2. Module (Anomaly Detection | Object Detection)
3. Method (depends on module)
4. Training images folder / dataset path
5. Epochs (autoencoder / YOLO as applicable)

---

## Pipeline palette sections

| Section | Node types |
|---------|------------|
| **General** | Source Image, Crop, Constant Threshold |
| **Preprocessing** | Blur, Morphology, Threshold Image, Contrast |
| **Color** | Color Threshold, Color Presence |
| **ROI** | ROI Rectangle, ROI Circle, ROI Free-hand, ROI Combine |
| **Fixture** | Fixture (pose-based alignment) |
| **Anomaly Detection** | Anomaly Detection |
| **Verdicts** | Threshold Verdict, Count Verdict, Math, Combine Verdicts |
| **Outputs** | Display Output, Score Output, Heatmap Output, Blob Output, Measurement Output, Output Pose |
| **Edge Measurement** | Caliper Distance, Caliper Angle, Caliper Position, Calibration, Calibrate Measurement, Tolerance Verdict |
| **Geometry** | Circle Fit |
| **Blob Analysis** | Blob Detect, Blob Filter |
| **Template Matching** | Template Match |
| **Object Detection** | Object Detect, Image Classify |
| **Text / OCR** | Barcode Read, QR Code Read, Printed Text (OCR), Text Match Verdict, Text Output |

---

## Pipeline node types (full)

| Node | Role |
|------|------|
| `SourceImageNode` | Load image from file or folder index |
| `CropNode` | Crop/mask image using a wired `roi` config |
| `RoiRectangleNode` | Define rotatable rectangular ROI on wired image |
| `RoiCircleNode` | Define circular ROI (radius + rotation axes) on wired image |
| `RoiFreehandNode` | Define free-hand polygon ROI on wired image |
| `RoiCombineNode` | Merge two wired ROIs (union / intersection of per-part keep masks) |
| `ToolInferenceNode` | **Anomaly Detection** — score + heatmap from trained model |
| `ObjectDetectNode` | **Object Detection** — detection list + count + pose (YOLO; detect/OBB/segment) |
| `ImageClassifyNode` | Whole-image YOLO-cls classification → label + score |
| `BlobDetectNode` | Connected-component blob detection |
| `BlobFilterNode` | Filter blobs by area, aspect, etc. |
| `CaliperDistanceNode` | Edge-to-edge distance along scan band |
| `CaliperAngleNode` | Line fit angle in scan band |
| `CaliperPositionNode` | Edge position along scan band |
| `ThresholdVerdictNode` | Compare score vs threshold → verdict |
| `TemplateMatchNode` | **Template Matching** — match_list + count + pose (ORB/RANSAC, flat textured parts) |
| `ToleranceVerdictNode` | Compare measurement vs tolerance → verdict |
| `CountVerdictNode` | Compare a `count` vs expected quantity (exact / min / range) → verdict |
| `CombineNode` | Combine two verdict inputs (`verdict_a`, `verdict_b`; modes `all_pass` = AND, `any_pass` = OR; legacy `any_defect` → `all_pass`) |
| `ConstantThresholdNode` | Emit fixed threshold value |
| `CalibrationConstantNode` | Emit a pixel→mm calibration (mm per pixel) |
| `CalibrateMeasurementNode` | Convert a measurement to mm using a wired calibration |
| `DisplayOutputNode` | Generic wildcard (`any`) display / tap — renders whatever feeds it |
| `TextReadNode` | Read text / barcodes (OCR / barcode / qrcode; `Barcode Read` / `QR Code Read` / `Printed Text (OCR)` are fixed-mode variants) |
| `TextMatchVerdictNode` | Regex match (any / all / none) over recovered text → verdict |
| `ScoreOutputNode` | Display / tap score |
| `HeatmapOutputNode` | Display / tap heatmap |
| `BlobOverlayOutputNode` | Display blob overlays |
| `CaliperMeasurementOutputNode` | Display caliper measurement overlay |
| `PoseOutputNode` | Display detection pose / OBB heading |
| `TextOutputNode` | Display recovered text / barcodes |
| `BlurNode` / `MorphologyNode` / `ThresholdImageNode` / `ContrastNode` | Preprocessing (image → image) |
| `ColorThresholdNode` | HSV band → mask image |
| `ColorPresenceNode` | HSV band area fraction → score (+ mask) |
| `CircleFitNode` | Fit dominant circle → diameter measurement |
| `MathNode` | Combine two scores (add/sub/mul/div/min/max) |
| `FixtureNode` | Turn a wired `pose` into a `fixture` transform that repositions downstream ROIs |

**Port kinds** (`core/pipeline/specs.py`): `image`, `roi`, `score`, `heatmap`, `threshold`, `verdict`, `blob_list`, `measurement`, `detection_list`, `match_list`, `pose`, `count`, `calibration`, `text_list`, `label`, `fixture`. Connections require matching kinds; `any` (`ANY_KIND`) is the only wildcard (used by `DisplayOutputNode`).

**Legacy:** `CropRoiNode` documents auto-migrate to `CropNode` + an ROI definition node on load (`serialization._migrate_crop_roi_nodes`).

---

## ROI system (`core/roi.py`)

- **Shape types:** `rectangle`, `circle`, `freehand`, `combined` (multi-part)
- **Keep modes (per ROI module):** `inner` (keep inside shape), `outer` (keep outside shape)
- **Crop:** `CropNode` takes `image` + `roi`; `crop_from_roi_config()` applies mask
- **Combine:** `RoiCombineNode` wires `roi_a` + `roi_b`; `combine_roi_configs()` flattens parts and merges **keep masks** (not raw geometry):
  - **Intersection** (default) — e.g. inner rect ∩ outer circle → square ring
  - **Union** — keep where either part's rule applies
- **Picker UI:** `ui/roi_shape_viewer.py` — draw, move, resize, rotate (rect/circle), free-hand stroke; auto-commit on release
- **Serialization:** ROI configs stored on ROI nodes; combine node stores `mode` only

---

## Tool registry (`core/tools/registry.py`)

| Tool key | Adapter | Used by |
|----------|---------|---------|
| `AnomalyDetection` | `ForgeVisionTool` | `ToolInferenceNode` |
| `ObjectDetection` | `ObjectDetectionTool` | `ObjectDetectNode` |
| `BlobAnalysis` | `BlobAnalysisTool` | Blob nodes (inline, not ToolInference) |
| `Caliper` | `CaliperTool` | Caliper nodes (inline) |
| `TemplateMatching` | `TemplateMatchingTool` | `TemplateMatchNode` |
| `Dummy` | `DummyTool` | Fallback when `USE_DUMMY=True` |

---

## Model system

### On-disk layout
```
models/manifest.json          # registry of ModelRecord rows
models/<uuid>/...pth          # anomaly weights per trained model
models/<uuid>/...pt           # YOLO weights per trained detection model
thresholds.json               # active thresholds keyed by module::method
```

### ModelRecord (`core/models/records.py`)
- `category` = **module id** (e.g. `anomaly_detection`, `object_detection`)
- `method` = UI method id (`patchwork` | `autoencoder` | `yolo`)
- `key` = `{category}::{method}` — one **active** model per key
- `is_active` — which weights/threshold inference uses for that key

### Module registry (`core/models/modules.py`)
- `anomaly_detection` → `patchwork` (ForgeVision patchcore), `autoencoder`
- `object_detection` → `yolo` (Ultralytics backend)
- `blob_analysis`, `template_matching` → non-trainable (config-driven, no Models-tab training)
- Legacy MVTec category names migrate to `anomaly_detection`; `patchcore` → `patchwork`

### Training (`core/models/trainer_factory.py`)
- `create_trainer()` → `_ModuleTrainer` dispatching to ForgeVision + YOLO trainers
- Falls back to `DummyTrainer` / `DummyDetectionTrainer` when backends unavailable
- Unique model names enforced in `ModelStore.add()` / `update()`

### Pipeline ↔ Models integration
- Anomaly presets: `{model_name}|{record_uuid}`; UI shows name only
- Object detection: active `object_detection::yolo` record wired in `ObjectDetectNode`
- `ForgeVisionTool.list_presets()` / detection preset helpers read manifest only

### Active model resolution (`core/models/resolver.py`)
Priority: active manifest record with existing weights → legacy checkpoint paths

---

## Caliper measurement (`core/caliper.py`, `core/caliper_zones.py`)

- **Distance:** scan band between two edges (outer/inner/any polarity)
- **Angle:** `cv2.fitLine` in band
- **Position:** single edge along directed scan line
- Interactive zone picker converts norm rect ↔ scan geometry (`caliper_picker_dialog.py`)
- Overlays in `ui/widgets.py` (`measurement_overlay` branches per geometry type)
- Units: **px** (distance/position), **deg** (angle); optional **mm** via `Calibration` (mm/px) + `CalibrateMeasurementNode`
- Optional sub-pixel edge refinement: `subpixel_edge_finder` / `measure_*(subpixel=True)` (parabolic peak interpolation; pixel resolution is the default)

---

## Object detection (`core/object_detection.py`, `core/tools/direction_resolver.py`)

- Ultralytics YOLO inference; OBB boxes with heading refinement via width heuristic
- `PoseOutputNode` + `detection_overlay.py` for directional pose display
- Training via Models tab → `YoloTrainer` when ultralytics installed

---

## Blob analysis (`core/blob_analysis.py`)

- OpenCV connected components; configurable thresholds and morphology
- `BlobDetectNode` → `BlobFilterNode` → `BlobOverlayOutputNode` chain

---

## ForgeVision adapter

- `ForgeVisionTool.load(preset)` resolves record, loads weights on CPU by default (`FORGEVISION_DEVICE=cpu`)
- `infer(roi_bgr)` → `(score, anomaly_map)`
- Verdict rule: **PASS when score < threshold**

---

## Key files (by task)

| Task | Files |
|------|-------|
| Add pipeline node type | `core/pipeline/specs.py`, `core/pipeline/node.py`, `ui/pipeline/canvas.py`, `ui/pipeline/node_properties.py` |
| Add inspection module/method | `core/models/modules.py`, trainer in `core/tools/` |
| Caliper logic / overlay | `core/caliper.py`, `core/caliper_zones.py`, `ui/widgets.py` |
| ROI config / crop / combine | `core/roi.py`, `ui/roi_shape_viewer.py`, `ui/pipeline/roi_picker_dialog.py` |
| Object detection | `core/object_detection.py`, `core/tools/object_detection_tool.py`, `ui/pipeline/detection_overlay.py` |
| Blob analysis | `core/blob_analysis.py`, `ui/pipeline/blob_overlay.py` |
| Preprocessing / color / geometry / fixture | `core/preprocess.py`, `core/color_tools.py`, `core/geometry.py`, `core/fixture.py` (+ nodes in `core/pipeline/node.py`) |
| App icons / bundled assets | `ui/assets.py`, `assets/forgestation_*.png`, `scripts/make_ico.py` |
| Change global theme | `ui/theme.py`, `main.py` |
| Model store / manifest | `core/models/store.py` |
| Pipeline execution | `core/pipeline/executor.py`, `ui/pipeline/runner.py` |
| Save/load pipeline | `core/pipeline/serialization.py`, `ui/pipeline/pipeline_window.py` |
| ViewModels | `ui/viewmodels/pipeline_vm.py`, `models_tab_vm.py`, `main_window_vm.py` |

---

## Testing

```
tests/
├── test_pipeline.py, test_pipeline_ui.py, test_pipeline_vm.py
├── test_caliper.py, test_caliper_zones.py, test_measurement_overlay.py
├── test_blob_analysis.py, test_blob_ui.py
├── test_object_detection.py, test_object_detection_ui.py, test_pose_output.py
├── test_direction_resolver.py, test_visual_axis.py, test_obb_label_export.py
├── test_model_store.py, test_modules.py, test_model_presets.py
├── test_roi.py, test_source_image.py
├── test_forgevision_trainer.py, test_forgevision_active_load.py  # skip if no FV
├── test_trainer_factory.py, test_trainer.py, test_backend_resolver.py
├── test_active_model_resolver.py, test_tools.py, test_thresholds.py
├── test_template_matching.py, test_template_ui.py               # template matching (shipped)
├── test_models_tab.py, test_models_tab_vm.py, test_main_window_vm.py
└── test_core.py, test_export.py, test_logging_setup.py, ...
```

```powershell
python -m pytest
```

Current suite: **595 tests** — 593 passed, 2 skipped (skip count depends on installed optional backends).

---

## Build / config flags

| Flag / setting | Location | Meaning |
|----------------|----------|---------|
| `USE_DUMMY = False` | `core/__init__.py` | When True, all inference uses DummyTool |
| `FORGEVISION_DEVICE=cpu` | env | Set during model load in UI thread |
| `AppSettings` | `ui/app_settings.py` | QSettings: window geometry, legacy fields |
| `PIPELINE_VERSION` | serialization | Pipeline JSON schema version |

---

## Recent completed work

1. **ROI refactor:** split `CropRoiNode` → `CropNode` + ROI palette (`RoiRectangleNode`, `RoiCircleNode`, `RoiFreehandNode`, `RoiCombineNode`); `core/roi.py`; interactive shape picker with rotation/axes; inner/outer keep per module; combine respects per-part keep masks (intersection/union)
2. **Pipeline wiring:** input ports limited to one wire each (no fan-in); `CombineNode` uses `verdict_a` / `verdict_b` with `all_pass` (AND) / `any_pass` (OR) modes (legacy `any_defect` migrates to `all_pass`)
3. **Branding / packaging:** ForgeStation logo PNGs in `assets/`; `ui/assets.py` multi-size window icon; `scripts/make_ico.py` + `forgestation.ico` for PyInstaller exe
4. **Models tab:** manifest store, ForgeVision + YOLO training, UI workers, active model wiring
5. **Five inspection tools:** anomaly detection, object detection (YOLO detect/OBB/segment + pose), blob analysis, caliper (distance/angle/position), template matching
6. **Pipeline editor:** DAG canvas, bidirectional port dragging, save/load JSON, per-node run
7. **Caliper zone picker:** interactive scan-band ROI on source/crop chains
8. **MVVM:** ViewModels for pipeline, models tab, main window
9. **UI theme:** dark Fusion industrial palette
10. **Test suite:** 595 tests covering core logic, VMs, and Qt UI (with skips for optional deps)
11. **GitHub readiness:** README, docs screenshots, MIT license, expanded `.gitignore`
12. **Module expansion:** preprocessing (blur/morphology/threshold/contrast), color (threshold/presence), geometry (circle fit), fixture alignment, text/OCR (barcode/QR/OCR + regex verdict), math, count verdict, px→mm calibration, sub-pixel caliper, image classification, generic Display Output
13. **App UX:** Help tab + canvas hover help, live preview, undo/redo, batch report, bundled example pipelines (`examples/`)
14. **Packaging:** trained `models/` weights bundled into the PyInstaller build when present (`weights_search_base_dirs`)

---

## Known limitations / not yet done

- Blob analysis and caliper are OpenCV-only (no ML training path beyond config)
- Trained weights under a local `models/` folder are bundled into the PyInstaller build when present (resolved via `weights_search_base_dirs`); skipped when absent
- No light theme toggle
- Caliper: sub-pixel refinement and px→mm calibration are opt-in (pixel resolution is the default); calibration is linear/isotropic, no lens-distortion correction
- PDF report / batch inspection code exists in `core/` but not primary UI flow
- ForgeVision is external sibling repo — not vendored
- Template matching is scoped to flat textured parts (ORB features); low-texture / 3-D / heavily occluded parts are out of scope

---

## Dependencies

**Runtime (`requirements.txt`):** PySide6, numpy, opencv-python, pytest, reportlab

**Optional / dev:** forgevision + torch (editable install), ultralytics + pillow + pyinstaller (`requirements-dev.txt`)

---

## Conventions for contributors / AI

- Minimize scope; match existing patterns
- Keep `core/` Qt-free
- Tests after behavioral changes
- Do not commit unless asked
- Pipeline edges always stored output→input regardless of drag direction
- UI method ids (`patchwork`) ≠ ForgeVision ids (`patchcore`) — use `forgevision_method()` at the boundary

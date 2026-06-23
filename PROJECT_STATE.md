# ForgeStation — Project State

> Handoff document for AI assistants. Last updated: 2026-06-23.

## What this is

**ForgeStation** is a PySide6 desktop app for **2D industrial visual inspection**. Users build node-based **pipelines** (drag-and-drop DAG editor), train and manage ML models on a **Models** tab, and run inference through four shipped inspection tools:

1. **Anomaly detection** — ForgeVision PatchCore / autoencoder (optional sibling repo `../forgevision`)
2. **Object detection** — YOLO via Ultralytics, with OBB heading refinement
3. **Blob analysis** — connected-component detect + filter (OpenCV, no training)
4. **Caliper / edge measurement** — distance, angle, and position along scan bands (OpenCV, pixel resolution)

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

- **Tests:** `python -m pytest` → **326 passed**, **2 skipped** (ForgeVision-only / Ultralytics-only integration tests)
- **Build:** `pyinstaller forgestation.spec` → `dist\ForgeStation.exe`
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
└── Models tab    → ui/models_tab.py + ui/training_worker.py (QThread)
                    ui/viewmodels/models_tab_vm.py

core/             → Qt-free logic (testable without PySide6)
├── pipeline/     → graph, specs, executor, serialization, topology
├── models/       → manifest store, training, presets, resolver
├── tools/        → ForgeVision, YOLO, blob, caliper, dummy adapters
├── caliper.py    → distance / angle / position measurement
├── blob_analysis.py
├── object_detection.py
├── template_matching.py   (scaffold — not a shipped tool)
├── thresholds.py → thresholds.json read/write
└── export.py     → heatmap colorization, PDF report helpers

ui/theme.py       → global Fusion dark theme + pipeline canvas colors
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
- **Connections:** drag from any port (input or output); edges stored canonically as **output → input**.
- **Zone pickers:** interactive ROI crop (`roi_picker_dialog.py`), caliper scan bands (`caliper_picker_dialog.py`).
- **Theme:** dark industrial palette (slate + forge-orange accent) via `ui/theme.py`.

### Models tab
- Table of trained models (Name, Module, Method, Trained, # Images, Threshold, Active).
- Actions: Train New, Retrain, Set Active, Delete.
- Training runs on background thread with inline progress bar.
- **Trainable modules:** `anomaly_detection` (patchwork | autoencoder), `object_detection` (yolo).
- **Non-trainable modules in registry:** `blob_analysis`, `template_matching` (scaffold).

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
| **General** | Source Image, Crop ROI, Anomaly Detection, Threshold Verdict, Combine Verdicts, Constant Threshold |
| **Outputs** | Score Output, Heatmap Output, Blob Output, Measurement Output, Output Pose |
| **Edge Measurement** | Caliper Distance, Caliper Angle, Caliper Position, Tolerance Verdict |
| **Blob Analysis** | Blob Detect, Blob Filter |
| **Object Detection** | Object Detect |
| **Template Matching** | Template Match *(scaffold — in palette but not advertised as shipped)* |

---

## Pipeline node types (full)

| Node | Role |
|------|------|
| `SourceImageNode` | Load image from file or folder index |
| `CropRoiNode` | Crop ROI from image (norm rect + picker) |
| `ToolInferenceNode` | **Anomaly Detection** — score + heatmap from trained model |
| `ObjectDetectNode` | **Object Detection** — detection list + count (YOLO) |
| `BlobDetectNode` | Connected-component blob detection |
| `BlobFilterNode` | Filter blobs by area, aspect, etc. |
| `CaliperDistanceNode` | Edge-to-edge distance along scan band |
| `CaliperAngleNode` | Line fit angle in scan band |
| `CaliperPositionNode` | Edge position along scan band |
| `ThresholdVerdictNode` | Compare score vs threshold → verdict |
| `ToleranceVerdictNode` | Compare measurement vs tolerance → verdict |
| `CombineNode` | Combine multiple verdicts (any_defect mode) |
| `ConstantThresholdNode` | Emit fixed threshold value |
| `ScoreOutputNode` | Display / tap score |
| `HeatmapOutputNode` | Display / tap heatmap |
| `BlobOverlayOutputNode` | Display blob overlays |
| `CaliperMeasurementOutputNode` | Display caliper measurement overlay |
| `PoseOutputNode` | Display detection pose / OBB heading |
| `TemplateMatchNode` | *(scaffold — not shipped)* |

**Port kinds** (`core/pipeline/specs.py`): `image`, `roi_image`, `norm_rect`, `score`, `heatmap`, `threshold`, `verdict`, `blob_list`, `measurement`, `detection_list`, `match_list`, `pose`, `count`. Connections require matching kinds.

---

## Tool registry (`core/tools/registry.py`)

| Tool key | Adapter | Used by |
|----------|---------|---------|
| `AnomalyDetection` | `ForgeVisionTool` | `ToolInferenceNode` |
| `ObjectDetection` | `ObjectDetectionTool` | `ObjectDetectNode` |
| `BlobAnalysis` | `BlobAnalysisTool` | Blob nodes (inline, not ToolInference) |
| `Caliper` | `CaliperTool` | Caliper nodes (inline) |
| `TemplateMatching` | `TemplateMatchingTool` | `TemplateMatchNode` *(scaffold)* |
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
- `blob_analysis`, `template_matching` → non-trainable placeholders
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
- Units: **px** (distance/position), **deg** (angle) — no px→mm calibration yet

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
| Object detection | `core/object_detection.py`, `core/tools/object_detection_tool.py`, `ui/pipeline/detection_overlay.py` |
| Blob analysis | `core/blob_analysis.py`, `ui/pipeline/blob_overlay.py` |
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
├── test_forgevision_trainer.py, test_forgevision_active_load.py  # skip if no FV
├── test_trainer_factory.py, test_trainer.py, test_backend_resolver.py
├── test_active_model_resolver.py, test_tools.py, test_thresholds.py
├── test_template_matching.py, test_template_ui.py               # scaffold tool
├── test_models_tab.py, test_models_tab_vm.py, test_main_window_vm.py
└── test_core.py, test_export.py, test_logging_setup.py, ...
```

```powershell
python -m pytest
```

Current suite: **326 passed**, **2 skipped**.

---

## Build / config flags

| Flag / setting | Location | Meaning |
|----------------|----------|---------|
| `USE_DUMMY = False` | `core/__init__.py` | When True, all inference uses DummyTool |
| `FORGEVISION_DEVICE=cpu` | env | Set during model load in UI thread |
| `AppSettings` | `app_settings.py` | QSettings: window geometry, legacy fields |
| `PIPELINE_VERSION` | serialization | Pipeline JSON schema version |

---

## Recent completed work

1. **Models tab:** manifest store, ForgeVision + YOLO training, UI workers, active model wiring
2. **Four inspection tools:** anomaly detection, object detection (YOLO-OBB + pose), blob analysis, caliper (distance/angle/position)
3. **Pipeline editor:** DAG canvas, bidirectional port dragging, save/load JSON, per-node run
4. **Caliper zone picker:** interactive scan-band ROI on source/crop chains
5. **MVVM:** ViewModels for pipeline, models tab, main window
6. **UI theme:** dark Fusion industrial palette
7. **Test suite:** 326 tests covering core logic, VMs, and Qt UI (with skips for optional deps)
8. **GitHub readiness:** README, docs screenshots, MIT license, expanded `.gitignore`

---

## Known limitations / not yet done

- Blob analysis and caliper are OpenCV-only (no ML training path beyond config)
- Model weights not bundled in PyInstaller build
- No light theme toggle
- Caliper: pixel-resolution edges only; no sub-pixel refinement or px→mm calibration
- PDF report / batch inspection code exists in `core/` but not primary UI flow
- ForgeVision is external sibling repo — not vendored
- Metrics block in manifest may still have legacy `category: bottle` / `method: patchcore` (cosmetic)

### Scaffolded / not active

- **Template matching** (`TemplateMatchNode`, `core/template_matching.py`) — code and tests exist in-repo but this is not a shipped inspection tool; public docs list the four active tools only.

---

## Dependencies

**Runtime (`requirements.txt`):** PySide6, numpy, opencv-python, pytest, reportlab

**Optional / dev:** forgevision + torch (editable install), ultralytics (`requirements-dev.txt`), pyinstaller

---

## Conventions for contributors / AI

- Minimize scope; match existing patterns
- Keep `core/` Qt-free
- Tests after behavioral changes
- Do not commit unless asked
- Pipeline edges always stored output→input regardless of drag direction
- UI method ids (`patchwork`) ≠ ForgeVision ids (`patchcore`) — use `forgevision_method()` at the boundary

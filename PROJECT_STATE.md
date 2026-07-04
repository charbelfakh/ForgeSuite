# ForgeStation — Project State

> Handoff document for AI assistants. Last updated: 2026-07-01.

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

- **Tests:** `python -m pytest` → **680 passed**, **2 skipped** (optional-backend integration: ForgeVision, Ultralytics, reportlab, OCR/barcode engines)
- **MCP server:** `python -m mcp_server` (stdio; `mcp` SDK in `requirements-dev.txt`)
- **ForgeAssist panel:** optional in-app Claude-powered panel (provider SDKs in `requirements-dev.txt`); dockable/undockable; off by default, network-gated
- **Build:** `python scripts/make_ico.py` then `pyinstaller forgestation.spec` → `dist\ForgeStation.exe`
- **Logs:** `./logs/forgestation.log`

---

## Architecture (layering)

```
main.py
├── File tab      → shell popup launcher (ui/main_window.py, far left): opens the
│                   pipeline's New/Save/Load/Undo/Redo + Examples submenu + Help +
│                   About popup instead of a page
├── Pipeline tab  → ui/pipeline/pipeline_window.py
│   ├── Pipelines → ui/pipeline/pipeline_list_panel.py (leftmost panel: open-pipeline list)
│   ├── Canvas    → ui/pipeline/canvas.py (QGraphicsScene/View, palette sections)
│   ├── Runner    → ui/pipeline/runner.py + ui/workers.py (QThread)
│   ├── Properties→ ui/pipeline/node_properties.py (+ ROI / caliper / template pickers)
│   └── ViewModels→ ui/viewmodels/pipeline_vm.py, pipeline_result.py, pipelines_vm.py
├── Models tab    → ui/models_tab.py + ui/training_worker.py (QThread)
│                   ui/viewmodels/models_tab_vm.py
└── Help          → ui/help_tab.py (module/category/ForgeAssist reference; core/help_content.py).
                    No longer a shell tab: a hidden QTabWidget page opened from the
                    File menu's Help entry. Examples is now the File menu's Examples submenu.

core/             → Qt-free logic (testable without PySide6)
├── pipeline/     → graph, specs, executor, serialization, topology
├── models/       → manifest store, training, presets, resolver
├── tools/        → ForgeVision, YOLO, blob, caliper, dummy adapters
├── caliper.py    → distance / angle / position measurement
├── roi.py        → ROI config, mask/crop, combine, overlays (Qt-free)
├── asset_paths.py → resolve bundled/relative example asset paths (dev + _MEIPASS)
├── blob_analysis.py
├── preprocess.py   → blur / morphology / threshold / contrast (image conditioning)
├── color_tools.py  → HSV color mask + presence fraction
├── geometry.py     → circle fitting (diameter measurement)
├── fixture.py      → pose-based image alignment / fixturing
├── text_reading.py → OCR / barcode (lazy pyzbar / pytesseract + Dummy)
├── object_detection.py
├── template_matching.py   → ORB + RANSAC homography (flat textured parts)
├── thresholds.py → reads ForgeVision per-model threshold files
└── export.py     → heatmap colorization, PDF report helpers

ui/theme.py       → global Fusion dark theme + pipeline canvas colors
ui/assets.py      → asset_path() + app_window_icon() (dev + PyInstaller _MEIPASS)
assets/           → forgestation_*.png logos + forgestation.ico (exe icon)

mcp_server/       → headless stdio MCP server (imports core/ only; optional `mcp` SDK)
├── tools.py      → pure tool fns: list_node_types / validate / run / load / save / list_presets
├── server.py     → FastMCP wrapper (lazy-imports the SDK)
└── __main__.py   → `python -m mcp_server`

ui/pipeline/assistant_panel.py     → ForgeAssist chat panel (View, Claude-powered)
ui/viewmodels/assistant_vm.py      → AssistantViewModel + worker (Anthropic agentic loop)
ui/assistant_client.py             → credential resolution + client (optional `anthropic` SDK)
```

**Design rules in practice:**
- Business logic stays in `core/` (no Qt imports).
- ForgeVision / PyTorch imports only in `core/tools/forgevision_trainer.py` and `core/tools/forgevision_tool.py`.
- Ultralytics imports lazy inside `core/tools/yolo_trainer.py` / `object_detection_tool.py`.
- UI uses QThread workers for training, model loading, and pipeline runs.
- Trained models load once and are cached **process-wide** (`core/tools/object_detection_tool.py`, `core/tools/forgevision_tool.py`; keyed by weights path + mtime + size). The runtime graph is rebuilt every run, so this cache is what stops repeat runs from reloading weights; a retrained file at the same path invalidates by mtime, and `MainWindowViewModel._on_models_registry_changed` clears both caches on any registry change. At UI startup `begin_background_warmup()` preloads every manifest model into these caches on a background `ModelWarmupWorker` (skipped in the dummy build), so the first inspection with an existing model is instant. Object-detection predictors are shared, so `_YoloPredictor` serializes inference with a lock; anomaly runs are already serialized (executor `max_workers=1` under reload specs).
- Pipeline documents are JSON-serializable (`core/pipeline/serialization.py`).
- MVVM: ViewModels in `ui/viewmodels/` orchestrate runs; views stay thin.

---

## UI tabs

### Pipeline tab
- Leftmost **Pipelines panel** (`ui/pipeline/pipeline_list_panel.py`, View) + **`PipelinesViewModel`** (`ui/viewmodels/pipelines_vm.py`): a list of open pipelines with a single active selection. **+ New** (or **Ctrl+N**) adds an empty pipeline; **Load Pipeline** and **Examples** add a named entry; double-click renames; a button / right-click menu removes (never below one). The list persists across restarts via `AppSettings.get/set_pipeline_workspace` (`ui/pipelines` QSettings key, JSON). There is still **one live `PipelineCanvasScene`**: the window snapshots it into the active entry (`to_canvas_dict`) and paints the newly selected entry back (`load_canvas_dict`) on `activeChanged`. **Switching clears the Result panel** (no per-pipeline result cache) and is **blocked while a run/auto-run is active**. Wiring: the panel emits scene-swapping *intents* (`newRequested`/`activateRequested`/`removeRequested`) the window guards + routes to the VM; rename is a pure data op applied straight to the VM.
- **Modules palette** (sections below): drag node types onto canvas.
- Center **canvas**: nodes, typed ports, edges, per-node ▶ run, double-click properties.
- Right **result panel**: heatmap / image / overlays / text. After a full run it **stacks one result block per end module** — every terminal node (no outgoing edge), in document order, in a vertical scroll area. Clicking a node or running a single block shows just that node's result. Resolution: `resolve_results_for_full_run` (plural, terminals) / `resolve_result_for_node` (single) in `ui/viewmodels/pipeline_result.py`; terminals via `core.pipeline.topology.terminal_node_ids`.
- **No top toolbar.** The run controls (run-delay spinbox + Run / Auto-Run / Live) live in the **Result panel header**, right of the "RESULT" title, via `CollapsiblePanel.add_header_trailing_widget`; `pipelineRunGroup` is transparent so the panel background is unchanged. New / Save/Load pipeline JSON, Undo/Redo, the **Examples** submenu, **Help**, and **About** all live in the single **File tab** popup; the Ctrl+N / Ctrl+S / Ctrl+L / Ctrl+Z / Ctrl+Y shortcuts still live on `PipelineWindow` and are unaffected.
- **Foldable panels:** Pipelines, Modules, Result, Output, and Assistant panels each have a header fold toggle (`ui/pipeline/collapsible_panel.py`, `CollapsiblePanel`) that collapses the panel to a thin strip within its splitter and restores prior sizes on expand. When collapsed the strip shows the panel name (rotated 90° clockwise on the narrow side-panel strips, inline on the full-width top/bottom strips) plus the fold arrow and is clickable anywhere to re-expand. The right column stacks **Result on top of the Assistant** in a vertical splitter; **Result is the fixed anchor (its fold toggle is hidden) and the Assistant** starts tucked down as a clickable strip at the bottom of that column (no toolbar button). Result must stay expanded: if both children of that vertical splitter collapsed to their strips, the height cap would propagate to the main splitter and implode the whole workspace.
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

### File launcher tab (Examples + Help now live inside it)
- **File** is the only launcher tab, at the far left (index 0) of the shell tab bar (`ui/main_window.py`); the visible tabs are **File / Pipeline / Models**. It is a **menu launcher, not a page**: activating it reverts to the previously active tab and drops the File popup anchored under the tab, so no empty page is ever shown. Because File is index 0, the shell explicitly starts on the Pipeline tab (`tabs.setCurrentWidget(self.pipeline)`). `MainWindow._on_tab_changed` dispatches through the `_menu_tabs` map (launcher tab index → opener) to `_open_file_menu`, anchored via `_anchor_below_tab`.
- **File** popup: `PipelineWindow._file_menu`, a `QMenu` (`pipelineFileMenu`) of labelled **New / Save Pipeline / Load Pipeline / Undo / Redo** actions (`act_new`/`act_save`/`act_load`/`act_undo`/`act_redo`), then (between Undo/Redo and About) the **Examples** submenu and a **Help** action (`act_help`), then a separated **About** action (`act_about` → `_on_about` → `ui/about_dialog.py:open_about_dialog`), built and wired in `PipelineWindow._build_file_menu()`. Undo/Redo actions enable/disable off the undo stack (`_on_can_undo_changed` / `_on_can_redo_changed` / `_update_undo_actions`). `open_file_menu(anchor)` calls `QMenu.popup(anchor)`. The About box (`AboutDialog`) shows the app name, `APP_VERSION` (from `ui/app_settings.py`), description, and credits.
- **Examples** submenu: `PipelineWindow._examples_menu`, the curated-examples `QMenu` (titled "Examples") built in `_build_examples_menu()` and nested into the File menu via `menu.addMenu(...)`.
- **Help** is no longer a shell tab: `MainWindow.help` stays a `QTabWidget` page (so it still renders in the central area) but its tab button is hidden via `setTabVisible(self._help_tab_index, False)`. The File-menu **Help** action fires `PipelineWindow.help_home_requested` → `MainWindow.show_help_home()` (switches to the page without changing topic); topic-targeted navigation still goes through `help_requested` → `show_help(topic_id)`.
- Menus/buttons are built on `PipelineWindow` so all pipeline logic stays local; only their placement moved off the toolbar. Save/Load/Undo/Redo shortcuts are standalone `QShortcut`s on `PipelineWindow`, independent of placement, so Ctrl+S / Ctrl+L / Ctrl+Z / Ctrl+Y keep working.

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
models/manifest.json          # registry of ModelRecord rows (each row carries its threshold)
models/<uuid>/...pth          # anomaly weights per trained model
models/<uuid>/...pt           # YOLO weights per trained detection model
models/<uuid>/eval/thresholds.json  # ForgeVision calibration output (read onto the record at train time)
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

## MCP server & ForgeAssist

Two optional, network-isolated-by-default integrations expose pipelines to Claude. Both
reuse `core.pipeline` (and `mcp_server.tools`); neither SDK is bundled by `forgestation.spec`.

### MCP server (`mcp_server/`)
- Headless **stdio** server, `python -m mcp_server`. Imports `core/` only — never `ui/`; `core/` stays Qt-free and MCP-SDK-free.
- Tools (`mcp_server/tools.py`, pure fns returning JSON-safe dicts): `list_node_types`, `validate_pipeline`, `run_pipeline`, `load_pipeline`, `save_pipeline`, `list_presets`. All failures returned as structured `{ok:false,error:{type,message}}`.
- `validate_pipeline` is **two-tier**: `structurally_valid` (node types / wiring / port kinds / cycles, from `NODE_SPECS` via `build_spec_graph` — no templates/presets/models loaded) and `valid` (also *runnable*: every runtime resource loads). A structurally valid but unrunnable doc (e.g. `TemplateMatchNode` with no template) can still be placed on a canvas.
- `server.py` wraps them with `FastMCP` (lazy SDK import); optional dep in `requirements-dev.txt`.

### ForgeAssist panel (`ui/pipeline/assistant_panel.py` + `ui/viewmodels/assistant_vm.py`)
- **ForgeAssist** chat panel (Claude-powered) that runs a **provider-agnostic** agentic tool-use loop on a `QThread`, streaming summarized reasoning. User messages render in blue, ForgeAssist replies in the brand accent.
- **Provider seam (`ui/providers/`):** the worker drives the loop over a neutral conversation/tool representation (`base.py`: `ToolSpec`/`ToolCall`/`ToolResult`/`TurnResult` + the `ChatProvider` protocol); each adapter renders it to one vendor's wire format. Adapters: `anthropic_provider.py` (Claude — Claude Code identity / subscription gate, Messages-API streaming), `openai_provider.py` (ChatGPT — Chat Completions streaming, accumulates split tool-call args), and `gemini_provider.py` (Gemini — `generate_content` streaming; no tool-call ids, so it matches function calls/responses by name). `assistant_client.build_provider(model)` dispatches on the selected provider and normalizes the model to that provider's family (`_model_for`). `TOOL_SPECS`/`SYSTEM_PROMPT` (provider-neutral) live in `assistant_vm.py`.
- **Dockable:** lives in the `CollapsiblePanel` strip at the bottom of the right column; an **Undock**/**Dock** toggle (`dockToggleRequested` signal → `PipelineWindow._toggle_assistant_dock`) reparents the same panel into a floating `_AssistantWindow` and back, preserving live VM/transcript state.
- Tools Claude can call: `get_pipeline` / `set_pipeline` (whole-document replace → `scene.load_canvas_dict`, one undoable step) / `run_pipeline` (real engine, awaits `runFinished`) via an injected **canvas bridge** on the window; `validate_pipeline` / `list_node_types` / `list_presets` reuse `mcp_server.tools`. `set_pipeline` gates on **structural** validity only (mirroring manual editing): a doc whose nodes aren't runnable yet is applied and the not-yet-runnable messages are returned as `warnings`. Three **multi-pipeline** bridge tools reach the open-pipeline workspace: `list_pipelines` (open tabs as `[{index,name,active}]`), `create_pipeline(name?, document?)` (validates like `set_pipeline`, then `PipelinesViewModel.add_pipeline` → a new activated tab; empty document = blank tab), and `switch_pipeline(index)` (snapshots the current canvas, then `set_active` — refused mid-run). `get`/`set`/`run` always act on the active pipeline, so `switch_pipeline` + `set_pipeline` edits any open tab. Two **examples** tools expose the bundled gallery: `list_examples` (reuses `mcp_server.tools`/`core.examples` → `[{id,name,description,available}]`, `available` false when a demo needs gitignored models/data) and `load_example(example_id)` (bridge `apply_example` → opens the example as a new tab with its authored layout; does **not** autorun — running is separately gated).
- **Token usage:** each adapter reports per-request usage on `TurnResult` (`input_tokens`/`output_tokens`); the worker sums them over the tool loop (`turnUsage` signal), the VM accumulates a running session total (`usageUpdated`), and the panel appends a muted footer after each turn ("Tokens — this turn … · session …"). `reset()` zeroes the session.
- **Layering:** `AssistantViewModel` imports only `QtCore` and the duck-typed bridge — never a View; canvas-touching tools are marshalled from the worker thread to the UI thread via a queued signal + per-call `queue.Queue`.
- **Auth (`ui/assistant_client.py`):** the credential button opens a chooser — *Use API key* (then pick the provider) or *Log in with Claude* (OAuth + PKCE, Anthropic-only, self-contained, no CLI). A **selected provider** (`provider.json`, default anthropic) scopes `resolve_status`: Anthropic resolves stored OAuth → stored API key → `ANTHROPIC_AUTH_TOKEN` → `ant auth login` profile; OpenAI/Gemini resolve stored API key → env (`OPENAI_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`). `logout` clears the selected provider's credential(s). Panel is **inert (offline) when none present**. Per-user config dir holds `oauth_tokens.json`, `api_keys.json` (provider→key), `provider.json`. Optional per-provider SDKs in `requirements-dev.txt`.
- **Model picker:** a combo in the credentials row, **hidden until connected** and revealed on `connectedChanged`, lists the active provider's models (`assistant_client.PROVIDER_MODELS`/`models_for`; Anthropic offers Opus 4.8 / 4.7 / 4.6, Sonnet 5 / 4.6, Haiku 4.5). The stored model default (`AppSettings.DEFAULT_ASSISTANT_MODEL` and `assistant_client._DEFAULT_MODELS["anthropic"]`) is **Haiku 4.5**, so a fresh install / first connect starts on Haiku until the user picks otherwise. Adaptive thinking (`thinking={"type":"adaptive"}`) is only sent for models that accept it (Fable 5 / Opus 4.6+ / Sonnet 4.6+ — `anthropic_provider._supports_adaptive_thinking`); Haiku 4.5 and other older models would 400 on it, so the parameter is omitted for them.
- **Effort picker:** a second combo (Low/Medium/High/xHigh/Max — `assistant_client.EFFORT_LEVELS`) beside the model picker, also hidden until connected. The stored level (`AppSettings.get/set_assistant_effort`, key `assistant/effort`, default `high`) is injected as `get_effort`/`set_effort` and passed to `build_provider(model, effort)`. `output_config={"effort":…}` is sent only for models that accept it (Fable 5 / Opus 4.5+ / Sonnet 4.6+ / Sonnet 5 — `anthropic_provider._supports_effort`); omitted (default effort) for Haiku 4.5 / Sonnet 4.5, which would 400. The stored model (`AppSettings.get/set_assistant_model`, key `assistant/model`, default `claude-opus-4-8`) is injected into the VM as `get_model`/`set_model`; `current_model()` normalizes it to the active provider's family (`assistant_client.normalize_model`) so a provider switch never highlights a foreign id. Selecting an item persists it for the next turn.
- **Guardrails (`assistant_vm.py`):** the tool surface is eleven app-scoped functions only (canvas + open-pipeline workspace + bundled Examples gallery; no filesystem-write / shell / network tool). **Permission modes** (`assistant_client.ASSISTANT_MODES`, gate in `_permission`, persisted `assistant/mode`, default **ask**) gate the five workspace-changing tools (`set_pipeline`, `create_pipeline`, `switch_pipeline`, `load_example`, `run_pipeline`); read-only tools (incl. `list_pipelines`, `list_examples`) are always allowed. Modes: **Ask questions** (confirm edits + runs), **Accept edits** (auto edits, confirm runs), **Plan mode** (read-only — both denied), **Auto** (still confirms every edit + run — lets the model chain steps with the user in the loop), **Bypass permissions** (the only mode that applies edits/runs without asking). `deny` returns a `PermissionError` tool result; `ask` marshals a `_ConfirmRequest` to the panel (`confirmationRequested`) which shows a modal yes/no while the worker blocks. The active mode is injected into the system prompt (`_MODE_NOTES`). A **token cost guard** (`SESSION_TOKEN_BUDGET` = 1,000,000) holds the next message and prompts (`budgetPrompt`) once the session crosses the ceiling; `approve_budget` raises it and resends. A successful edit emits `canvasEdited` → the panel prints a "Ctrl+Z to undo" hint. Residual risks (arbitrary local file reads via `SourceImageNode`; prompt injection) are documented in `docs/assistant-panel-plan.md` §Guardrails — both low-severity today because there is no exfiltration channel; **revisit before adding any output/export/network tool to the agent.**
- Design note: `docs/assistant-panel-plan.md` (incl. §Guardrails). Tests: `tests/test_assistant_vm.py` (fakes; no SDK/network). MCP tests: `tests/test_mcp_server.py`.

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
| Multiple open pipelines | `ui/pipeline/pipeline_list_panel.py`, `ui/viewmodels/pipelines_vm.py`, `ui/pipeline/pipeline_window.py`; persistence in `ui/app_settings.py` |
| ViewModels | `ui/viewmodels/pipeline_vm.py`, `pipelines_vm.py`, `models_tab_vm.py`, `main_window_vm.py` |
| MCP server tools | `mcp_server/tools.py`, `mcp_server/server.py` |
| In-app assistant | `ui/pipeline/assistant_panel.py`, `ui/viewmodels/assistant_vm.py`, `ui/assistant_client.py`, canvas bridge in `ui/pipeline/pipeline_window.py` |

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
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Current suite: **682 tests** — 680 passed, 2 skipped (skip count depends on installed optional backends). Includes `tests/test_mcp_server.py` and `tests/test_assistant_vm.py` (both use fakes — no `mcp`/`anthropic` SDK or network required).

Config lives in `pyproject.toml` (`[tool.pytest.ini_options]`), not `pytest.ini`. Test files run in **separate worker processes** via `pytest-xdist` (`addopts = -n auto --dist loadfile`): the suite mixes PySide6, torch/ultralytics and matplotlib in one interpreter, and without process isolation the accumulated native + Qt state faults during Qt event processing on Windows. `tests/conftest.py` forces Qt offscreen and the matplotlib Agg backend so the suite is headless-safe (CI). Pass `-n0` to disable parallelism when debugging with `--pdb`.

**Lint:** `ruff check .` — config in `pyproject.toml` (`select = ["E7", "E9", "F", "W", "I"]`). **CI:** `.github/workflows/ci.yml` runs ruff (Ubuntu) + the full suite (Windows, Python 3.11) on every push and pull request.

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
10. **Test suite:** 682 tests covering core logic, VMs, Qt UI, the MCP server, and the assistant (with skips for optional deps); pytest-xdist process isolation; headless via `tests/conftest.py`
11. **GitHub readiness:** README (with CI + ruff badges), docs screenshots, MIT license, expanded `.gitignore`; CI (`.github/workflows/ci.yml`) runs ruff + the suite; `ruff` lint config and pinned `requirements-*.txt` in `pyproject.toml`
12. **Module expansion:** preprocessing (blur/morphology/threshold/contrast), color (threshold/presence), geometry (circle fit), fixture alignment, text/OCR (barcode/QR/OCR + regex verdict), math, count verdict, px→mm calibration, sub-pixel caliper, image classification, generic Display Output
13. **App UX:** Help page (opened from the File menu) + canvas hover help, live preview, undo/redo, batch report, bundled example pipelines (`examples/`)
14. **Packaging:** trained `models/` weights bundled into the PyInstaller build when present (`weights_search_base_dirs`)
15. **MCP server (`mcp_server/`):** headless stdio server exposing pipeline build/validate/run/load/save/list tools to an MCP client; reuses `core.pipeline`; optional `mcp` SDK, not bundled
16. **ForgeAssist:** optional in-app Claude-powered panel (dockable/undockable) that edits the live canvas, creates/switches pipelines in the workspace, loads bundled examples, validates, and runs via an Anthropic agentic loop; offline/network-gated; optional `anthropic` SDK, not bundled
17. **Multiple pipelines:** leftmost Pipelines panel (`PipelineListPanel` + `PipelinesViewModel`) keeps several pipelines open and switches the single live scene between them; New/Load/Examples add entries, rename/remove supported; the open list persists across restarts (QSettings); switching clears the Result panel and is blocked mid-run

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

**Optional / dev:** forgevision + torch (editable install), plus everything in `requirements-dev.txt` — ultralytics + pillow + pyinstaller, the `mcp` SDK (MCP server), and the `anthropic` / `openai` / `google-genai` SDKs (in-app assistant) — none bundled by PyInstaller

---

## Conventions for contributors / AI

- Minimize scope; match existing patterns
- Keep `core/` Qt-free
- Tests after behavioral changes
- Do not commit unless asked
- Pipeline edges always stored output→input regardless of drag direction
- UI method ids (`patchwork`) ≠ ForgeVision ids (`patchcore`) — use `forgevision_method()` at the boundary

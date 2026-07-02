# ForgeStation

Desktop app for building and running **2D industrial visual-inspection pipelines**. Drag modules onto a node graph, wire typed ports, run inference, and inspect results in a live preview panel — no scripting required.

[![CI](https://github.com/charbelfakh/ForgeStation/actions/workflows/ci.yml/badge.svg)](https://github.com/charbelfakh/ForgeStation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## Screenshots

![Object detection (YOLO-OBB) with directional pose](docs/object_detection.png)

![Caliper edge measurement overlay](docs/caliper.png)

![Anomaly detection heatmap + score](docs/anomaly_detection.png)

![Pipeline editor — source image (screw)](docs/screw_source.png)

![Anomaly detection pipeline — bottle top defect](docs/bottle_anomaly_source.png)

## What you get

- **Pipeline tab** — visual DAG editor with a **Pipelines** panel (open several pipelines at once and switch between them), a module palette, per-node run, live preview, and a result panel (heatmaps, overlays, scores, measurements) that stacks one result per end module after a full run.
- **Multiple pipelines** — the leftmost **Pipelines** panel lists every open pipeline; selecting one shows it on the canvas. Add a new empty pipeline with **+ New** (or **Ctrl+N**), and loading a file or opening an example adds it to the list (rename via double-click, remove via the button / right-click menu). The open list is remembered across app restarts. Switching starts the Result panel fresh — re-run to see results for the selected pipeline. Switching is blocked while a run is in progress.
- **Models tab** — train and manage models (anomaly detection + object detection), set active weights per module/method, background training with progress.
- **File tab** — a drop-down popup (not a separate page) holding New Pipeline, Save Pipeline, Load Pipeline, Undo, Redo, an **Examples** submenu (bundled demo pipelines to load), a **Help** entry, and an **About** entry that opens a version/credits dialog; the keyboard shortcuts (Ctrl+N / Ctrl+S / Ctrl+L / Ctrl+Z / Ctrl+Y) keep working.
- **Help** — in-app reference for modules, categories, and ForgeAssist, with hover help on the canvas; opened from the File menu's **Help** entry.
- **Five inspection tools** — anomaly detection, object detection, blob analysis, caliper edge measurement, and template matching (see below).
- **ROI workflow** — separate Crop + shape ROI modules (rectangle, circle, free-hand), combine/intersect masks, inner/outer keep rules, interactive pickers.
- **MCP server** — headless stdio server (`python -m mcp_server`) that lets an MCP client (e.g. Claude) build, validate, and run pipelines programmatically. Optional, not bundled.
- **ForgeAssist** — optional in-app chat panel, powered by Claude, that can build, validate, run, and edit the live canvas. Dockable: undock into its own window and dock it back. Once you connect, a **model picker** and a **reasoning-effort picker** (Low → Max) appear next to the login button so you can switch between models (for Claude: Opus 4.8 / 4.7 / 4.6, Sonnet 5 / 4.6, Haiku 4.5) and tune how hard the model thinks. New connections start on **Haiku 4.5** by default; your choice is remembered after that. Options a given model doesn't support are applied only where valid. A **permission-mode picker** (Ask questions · Accept edits · Plan mode · Auto · Bypass permissions, default **Ask questions**) controls how the assistant's canvas edits and runs are gated — from confirming every change to read-only planning. Edits are always one Ctrl+Z to undo, and a per-session token budget prompts before it keeps spending. Off by default; network-gated behind a Claude login or API key.
- **682-test suite** — Qt-free core logic plus UI/VM tests; optional-deps tests skip cleanly. Runs in CI (GitHub Actions) with `ruff` linting.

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

### MCP server & ForgeAssist
Two optional, network-isolated-by-default integrations let Claude work with pipelines:
- **MCP server** (`mcp_server/`, `python -m mcp_server`) — a headless stdio server exposing tools to build/validate/run pipelines, list node types, and round-trip pipeline JSON. Imports `core/` only; the `mcp` SDK ships in `requirements-dev.txt` (or `pip install mcp`).
- **ForgeAssist panel** (`ui/pipeline/assistant_panel.py`) — an in-app chat panel (the **ForgeAssist** strip at the bottom of the right column) that drives a provider-agnostic agentic loop to read/edit the **live canvas** (whole-document replace, one undoable step), validate, and run. It can also manage the **open-pipeline workspace**: list the open pipelines, **create a new pipeline** tab, and **switch** to an existing one to edit it — so you can ask it for a fresh pipeline instead of overwriting the current canvas. It can browse and **load the bundled examples** too (opening one as a new tab), so "load the blob-count example and run it" works — it skips demos whose models/data aren't installed on this machine. Its edits only need to be *structurally* valid — like manual editing, it can place nodes that still need configuring (say, a Template Match without a template yet) and will tell you what's left to fill in. Works with **Claude** (Anthropic — "Login with Claude" OAuth or an API key), **ChatGPT** (OpenAI API key), or **Gemini** (Google API key). Use the **Undock**/**Dock** toggle in the panel header to float it in its own window and snap it back. **Inert offline by default** — enabled only when a credential is present. The provider SDKs ship in `requirements-dev.txt` (one SDK per provider; install only what you use). None of the `mcp`, `anthropic`, `openai`, or `google-genai` SDKs are bundled by the PyInstaller build.

### Caliper / edge measurement
Model-less edge measurement along interactive scan bands:
- **Distance** — edge-to-edge along a directed scan line
- **Angle** — line fit in a measurement band
- **Position** — single edge location along a scan

Tolerance verdict node compares measurements against limits. Optional **sub-pixel** edge refinement (parabolic interpolation, off by default) and optional **px→mm calibration** via a Calibration + Calibrate Measurement node pair (pixels remain the default when no calibration is wired).

## Architecture

```
main.py
├── File tab      (far left; popup launcher: new/save/load pipeline, undo/redo,
│                  Examples submenu, Help, About)
├── Pipeline tab  (node graph editor + result preview)
├── Models tab    (train / activate ML models)
└── Help          (module/category reference; hidden page opened from the File menu)

core/        Qt-free — pipeline executor, tools, caliper, blob, models, export
ui/          PySide6 views + ViewModels (MVVM); QThread workers for runs & training
mcp_server/  headless stdio MCP server (imports core/ only; optional `mcp` SDK)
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
pip install -e "..\forgevision"      # anomaly training/inference (sibling repo)
pip install -r requirements-dev.txt  # everything else: tests + lint (pytest, pytest-xdist, ruff),
                                     # YOLO training, pyinstaller, MCP server + ForgeAssist provider SDKs
```

The app **launches without** ForgeVision or Ultralytics — those backends aren't imported on the UI thread, so the window opens fast even if they're not installed. When trained models exist, a background warm-up shortly after launch preloads them into an in-memory cache that every run reuses, so the first inspection with an existing model doesn't pay the load cost (retraining a model refreshes the cache automatically). The MCP server and the ForgeAssist panel likewise stay dormant until their SDKs (in `requirements-dev.txt`) and a credential are present.

Logs: `./logs/forgestation.log`

## Local data & weights (not in git)

These paths are **gitignored** — place files locally after clone:

| Path | Purpose |
|------|---------|
| `data/` | Training images (e.g. MVTec AD: `data/<category>/train/good`, `test/`) |
| `datasets/` | Extra dataset exports (Roboflow, DOTA, etc.) |
| `models/` | Trained weights (`.pth`, `.pt`) and `manifest.json` (each record carries its threshold) |
| `assets/*.pt` | YOLO base weights (offline cache) for object-detection/classify training |
| `runs/` | Ultralytics training run output |

## Tests

```powershell
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

**682 tests** (pytest config lives in `pyproject.toml`). Test files run in separate
worker processes via **pytest-xdist** (`addopts = -n auto --dist loadfile`) — this
isolates the native + Qt state of PySide6 / torch / matplotlib, which otherwise
accumulates in one interpreter and faults during Qt event processing on Windows.
Pass `-n0` to disable parallelism when debugging a single test with `--pdb`.

Skip count depends on optional backends: ForgeVision, Ultralytics, reportlab (PDF/CSV
reports), and OCR/barcode engines (pyzbar/pytesseract) all skip cleanly when absent.
The MCP-server and assistant tests use fakes, so they run without the `mcp`/`anthropic`
SDKs.

### Lint

```powershell
ruff check .
```

Configured in `pyproject.toml` (`select = ["E7", "E9", "F", "W", "I"]`). Runs in CI on
every push and pull request.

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

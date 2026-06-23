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

- **Pipeline tab** — visual DAG editor with module palette, per-node run, save/load JSON pipelines, and a result panel (heatmaps, overlays, scores, measurements).
- **Models tab** — train and manage models (anomaly detection + object detection), set active weights per module/method, background training with progress.
- **Four inspection tools** — anomaly detection, object detection, blob analysis, and caliper edge measurement (see below).
- **326-test suite** — Qt-free core logic plus UI/VM tests; optional-deps tests skip cleanly.

## Features

### Anomaly detection
ForgeVision-backed PatchCore and autoencoder models. Score + heatmap outputs, threshold verdicts, ROI cropping. Requires the optional ForgeVision sibling package (`pip install -e "../forgevision"`) for real training/inference.

### Object detection
YOLO via Ultralytics with oriented bounding boxes and **directional pose** refinement (`direction_resolver` width heuristic). Detection overlays with class, confidence, and heading arrow.

### Blob analysis
Connected-component detection and filtering (OpenCV). Chain Blob Detect → Blob Filter → Blob Output for area/aspect-based QA checks. No model training — parameter-driven.

### Caliper / edge measurement
Model-less edge measurement along interactive scan bands:
- **Distance** — edge-to-edge along a directed scan line
- **Angle** — line fit in a measurement band
- **Position** — single edge location along a scan

Tolerance verdict node compares measurements against limits. Pixel units only (no px→mm calibration yet).

## Architecture

```
main.py
├── Pipeline tab  (node graph editor + result preview)
└── Models tab    (train / activate ML models)

core/   Qt-free — pipeline executor, tools, caliper, blob, models, export
ui/     PySide6 views + ViewModels (MVVM); QThread workers for runs & training
```

| Layer | Role |
|-------|------|
| `core/pipeline/` | DAG graph, node specs, executor, JSON serialization |
| `core/tools/` | Tool adapters (ForgeVision, YOLO, blob, caliper, dummy) |
| `core/models/` | Manifest store, training dispatch, active-model resolver |
| `core/caliper.py` | Distance / angle / position measurement |
| `ui/viewmodels/` | Pipeline, models tab, and main-window orchestration |
| `ui/pipeline/` | Canvas, properties, zone pickers, overlays |

**Design principles:** business logic in `core/` (no Qt imports); lazy optional imports for ForgeVision/torch and Ultralytics; pipeline edges stored output→input; one active model per `module::method` key.

See [PROJECT_STATE.md](PROJECT_STATE.md) for the full handoff document (node types, port kinds, file map, conventions).

## Pipeline modules

Palette sections in the editor:

| Section | Modules |
|---------|---------|
| General | Source Image, Crop ROI, Anomaly Detection, Threshold Verdict, Combine Verdicts, Constant Threshold |
| Outputs | Score, Heatmap, Blob, Measurement, Pose |
| Edge Measurement | Caliper Distance, Caliper Angle, Caliper Position, Tolerance Verdict |
| Blob Analysis | Blob Detect, Blob Filter |
| Object Detection | Object Detect |

> Template matching code exists in-repo as a scaffold but is **not** advertised as a shipped tool.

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

**326 passed, 2 skipped** (`pytest.ini` sets `pythonpath = .`). Skips: ForgeVision integration when package absent; Ultralytics integration when not installed.

## Build (optional)

```powershell
pip install -r requirements-dev.txt
pyinstaller forgestation.spec
```

Output: `dist\ForgeStation.exe`. Model weights are not bundled.

## Status & limitations

**What is validated in tests**

| Area | Test coverage |
|------|----------------|
| Blob analysis | Synthetic images (`tests/test_blob_analysis.py`) |
| Caliper (distance / angle / position) | Synthetic edge/step images (`tests/test_caliper.py`, `tests/test_measurement_overlay.py`, `tests/test_caliper_zones.py`) |
| Object detection | Synthetic geometry + mocked YOLO; full Ultralytics tests when installed |
| Anomaly (ForgeVision) | Unit tests use `DummyTool` / mocks; live FV tests skip when absent |
| UI / pipeline / VMs | Qt tests; ViewModel tests use temp dirs |

**Caliper** — pixel-resolution edges; measurements in **px** or **deg**; no sub-pixel or mm calibration.

**Object detection / OBB** — heading via width heuristic; limited real-image validation in-repo.

**ForgeVision** — external sibling package, not vendored; lazy imports; `DummyTrainer` fallback without it.

**Platform** — primary dev target is Windows; PySide6 + OpenCV are cross-platform.

## License

MIT — see [LICENSE](LICENSE).

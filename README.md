# ⚽ Football Video Analytics Platform

Production-grade AI-powered football video analytics platform that transforms broadcast match footage into structured player tracking data and tactical insights using computer vision, multi-object tracking, and spatial analytics.

The platform combines object detection, player tracking, pitch calibration, team identification, tactical analysis, and interactive visualizations through a scalable, modular, and production-oriented architecture.

> **Current Development Status:** Phase 1 (production foundation) and Phase 2 (YOLOv8-based detection engine) are complete. Multi-object tracking (ByteTrack), homography, formation detection, analytics, and visualization are being implemented in subsequent development phases.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
- [Detection Engine](#detection-engine)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Development Guide](#development-guide)
- [Testing](#testing)
- [Docker](#docker)
- [Roadmap](#roadmap)
- [Contribution Guide](#contribution-guide)
- [License](#license)

---

## Features

- AI-powered football video analysis from broadcast match footage.
- Player, goalkeeper, referee, and ball detection using YOLOv8 (Ultralytics), with configurable model variants (n/s/m/l/x) and custom/fine-tuned weights support.
- Synchronous single-image detection and asynchronous, progress-tracked video detection, both backed by the same service layer.
- Configurable frame annotation engine (per-class colors, confidence labels, HUD overlay, ball highlight).
- JSON and CSV prediction export, plus annotated video/image export.
- Multi-object player tracking using ByteTrack. *(planned — Phase 3)*
- Homography-based pitch coordinate transformation. *(planned — Phase 4)*
- Team assignment using jersey-color clustering and formation recognition. *(planned — Phase 5)*
- Player trajectories, heatmaps, and average position analysis. *(planned — Phase 6)*
- Interactive Streamlit dashboard, including a live detection workbench (upload, run, review, download).
- FastAPI backend for scalable video/image processing, with Swagger-documented endpoints.
- Production-grade architecture with configuration management, logging, testing, Docker, and CI/CD.

## Architecture

The platform follows a layered (clean) architecture. Dependencies point inward — the presentation layer depends on services and schemas, never the other way around:

```
┌─────────────────────────────────────────────────────────┐
│  Presentation:  FastAPI (src/api)   Streamlit (src/dashboard)  │
├─────────────────────────────────────────────────────────┤
│  Application:   src/services  (use-case orchestration)   │
├─────────────────────────────────────────────────────────┤
│  Domain:        src/core/interfaces (ports)               │
│                 src/detection, tracking, formation,        │
│                 homography, visualization, analytics       │
├─────────────────────────────────────────────────────────┤
│  Shared:        src/schemas (Pydantic models)              │
│                 src/exceptions (error hierarchy)            │
│                 src/utils (stateless helpers)                │
├─────────────────────────────────────────────────────────┤
│  Configuration: src/config (Settings)  +  configs/*.yaml    │
└─────────────────────────────────────────────────────────┘
```

Concrete computer-vision adapters (YOLO detector, ByteTrack tracker, mplsoccer/Plotly visualizers, ...) implement the abstract interfaces in `src/core/interfaces`, keeping the domain swappable and unit-testable via dependency inversion.

## Folder Structure

```
football-video-analytics-platform/
├── app/                    # Reserved for future top-level orchestration entrypoints
├── configs/                # YAML configuration (base + per-environment overrides)
├── data/                   # raw/ processed/ sample/ match footage and derived data
├── docs/                   # Architecture decision records, diagrams, design docs
├── models/weights/         # Downloaded/trained model weight files
├── notebooks/              # Exploratory data analysis / research notebooks
├── outputs/                # videos/ images/ predictions/{json,csv}/ reports/ - detection outputs
├── logs/                   # Rotating application log files
├── src/
│   ├── api/                # FastAPI app factory, middleware, routers, DI
│   ├── analytics/          # (Phase 6) match analytics engine implementation
│   ├── config/             # YAML loader + Pydantic Settings schema
│   ├── core/interfaces/    # Abstract interfaces (ports) for the domain
│   ├── dashboard/          # Streamlit app, pages, components, theming
│   ├── detection/          # YOLOv8 detector, class mapper, annotator, video/image loaders
│   ├── tracking/           # (Phase 3) ByteTrack multi-object tracker implementation
│   ├── formation/          # (Phase 5) clustering-based formation detector
│   ├── homography/         # (Phase 4) pitch calibration / perspective transform
│   ├── visualization/      # (Phase 7) overlay rendering, pitch plots, charts
│   ├── exceptions/         # Centralized exception hierarchy
│   ├── repositories/       # (Phase 3+) persistence abstractions
│   ├── schemas/            # Pydantic data models
│   ├── services/           # Detection service layer (video/image/export/stats/validation) + job registry
│   └── utils/              # Logging, filesystem, video, image, geometry, drawing, timing, validators
├── tests/
│   ├── unit/                # Fast, isolated tests
│   ├── integration/         # Full-stack tests (e.g. FastAPI TestClient)
│   └── performance/         # Hot-path performance regression guards
├── scripts/                # run_api.py, run_dashboard.py entry points
├── assets/videos/          # Sample/demo video assets
├── .github/workflows/      # CI pipeline (lint, test, Docker build)
├── Dockerfile              # Multi-stage production image
├── docker-compose.yml      # API + dashboard services
├── pyproject.toml          # Poetry, Black, Ruff, Mypy, coverage configuration
├── requirements.txt        # Pip-installable mirror of dependencies
├── pytest.ini              # Pytest configuration
└── .pre-commit-config.yaml # Pre-commit hook pipeline
```

Every domain package not yet implemented (`tracking`, `formation`, `homography`, `visualization`, `analytics`) contains a documented `__init__.py` explaining its future responsibility and which abstract interface it will implement — intentionally without placeholder logic.

## Detection Engine

Phase 2 adds a production YOLOv8 detection engine on top of the Phase 1 foundation, without modifying any completed architecture — only new modules inside `src/detection/`, `src/services/`, `src/api/routers/detection.py`, `src/dashboard/pages/1_Upload.py`, and matching config/schema/test additions.

### Pipeline

```
                 ┌────────────────────┐
 video/image ──▶ │ DetectionValidator │  (extension, size, existence checks)
                 └─────────┬──────────┘
                           ▼
     ┌──────────────────────────────────────┐
     │ VideoFrameLoader / ImageLoader        │  (frame streaming, frame_skip, batching)
     └─────────────────┬──────────────────────┘
                        ▼
     ┌──────────────────────────────────────┐
     │ YOLODetector (Ultralytics YOLOv8)     │  (device auto-detect, confidence/IoU
     │  └─ ClassMapper                       │   filtering, raw → canonical class names)
     └─────────────────┬──────────────────────┘
                        ▼
     ┌──────────────────────────────────────┐
     │ DetectionService                      │  (assembles FrameDetectionResult:
     │                                        │   detections, timing, image size, model)
     └─────────────────┬──────────────────────┘
                        ▼
        ┌───────────────┴────────────────┐
        ▼                                 ▼
┌───────────────────┐          ┌────────────────────────┐
│ DetectionAnnotator │          │ DetectionStatistics /   │
│ (boxes/labels/HUD) │          │ PredictionExporter       │
└───────────────────┘          │ (summary, JSON, CSV)     │
                                 └────────────────────────┘
```

`VideoDetectionService` and `ImageDetectionService` orchestrate the above for full videos and single images/folders respectively; both are thin composition-root consumers of `DetectionService`, sharing one `DetectionValidator` and one `DetectionAnnotator` instance (see `src/services/detection_factory.py`).

### Supported Classes

`player`, `goalkeeper`, `referee`, `ball`, and `unknown` (fallback for any class the active weights produce that isn't recognized). Raw model class names are mapped onto these via `ClassMapper`, which checks, in order: an explicit `detection.class_mapping` override in config, a built-in alias table (e.g. `"person"→"player"`, `"GK"→"goalkeeper"`), then exact (case-insensitive) matches — defaulting to `unknown`.

### Supported Models

| Variant | Default weights | Notes |
|---|---|---|
| `yolov8n` | `yolov8n.pt` | Fastest, lowest accuracy — default. |
| `yolov8s` | `yolov8s.pt` | |
| `yolov8m` | `yolov8m.pt` | |
| `yolov8l` | `yolov8l.pt` | |
| `yolov8x` | `yolov8x.pt` | Slowest, highest accuracy. |

Set `detection.model_variant` to select one of the above, or set `detection.weights_path` to point at custom/fine-tuned weights (e.g. a Roboflow football-detection export) — either an absolute path, a filename resolved against `models/weights/`, or a bare Ultralytics model name for auto-download. `GET /api/v1/detect/models` reports which variant is currently active.

### API Examples

```bash
# Run detection on a single image (synchronous)
curl -X POST http://localhost:8000/api/v1/detect/image \
  -F "file=@frame.jpg"

# Submit a video for detection (asynchronous — returns a job_id)
curl -X POST http://localhost:8000/api/v1/detect/video \
  -F "file=@match_clip.mp4"

# Poll job status/result
curl http://localhost:8000/api/v1/detect/status/<job_id>

# List available model variants
curl http://localhost:8000/api/v1/detect/models

# List supported detection classes
curl http://localhost:8000/api/v1/detect/classes
```

Full request/response schemas are available at `/docs` (Swagger UI) once the API is running.

### Configuration Examples

```yaml
# configs/base.yaml
detection:
  model_variant: "yolov8s"       # yolov8n | yolov8s | yolov8m | yolov8l | yolov8x
  weights_path: null              # or "football-players-v1.pt" / an absolute path
  confidence_threshold: 0.35
  iou_threshold: 0.45
  device: "auto"                  # auto | cpu | cuda | cuda:0 | mps
  image_size: 640
  batch_size: 8
  frame_skip: 0                   # 1 = process every other frame, etc.

output:
  save_json: true
  save_csv: true
  save_annotated_video: true
  video_codec: "mp4v"

drawing:
  colors:
    player: [255, 191, 0]
    ball: [0, 255, 0]
```

Or via environment variables (highest precedence):

```bash
export FTIP_DETECTION__MODEL_VARIANT=yolov8m
export FTIP_DETECTION__CONFIDENCE_THRESHOLD=0.5
export FTIP_DETECTION__DEVICE=cuda
```

### Performance Notes

- **Device resolution:** `device: "auto"` selects CUDA when `torch.cuda.is_available()`, otherwise falls back to CPU (logged either way). Explicit values (`cpu`, `cuda:0`, `mps`) are passed straight through.
- **Frame skipping:** `detection.frame_skip` trades temporal resolution for throughput — e.g. `frame_skip: 1` processes every other frame, roughly halving video processing time.
- **Batching:** `VideoFrameLoader.batches()` and `Detector.detect_batch()` allow batched inference (`detection.batch_size`) for higher GPU utilization than per-frame calls.
- **Model caching:** `get_detection_services()` caches the wired service bundle (and therefore the loaded model) process-wide via `lru_cache`, so weights are loaded once per process, not per request.
- **Throughput reporting:** every `VideoDetectionResult` reports `processing_fps` (frames processed per second by this pipeline) alongside the source video's native `fps`, so real-world throughput is always visible in the API response, dashboard, and JSON export.

## Installation

**Prerequisites:** Python 3.12, [Poetry](https://python-poetry.org/), Docker (optional).

```bash
git clone https://github.com/<your-username>/football-video-analytics-platform.git
cd football-video-analytics-platform

# Install dependencies
poetry install

# Copy environment template
cp .env.example .env

# Install pre-commit hooks
poetry run pre-commit install
```

Alternatively, using pip directly:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

```bash
# Run the FastAPI service (http://localhost:8000/docs for Swagger UI)
poetry run python scripts/run_api.py

# Run the Streamlit dashboard (http://localhost:8501)
poetry run python scripts/run_dashboard.py
```

Both entry points read every setting (host, port, reload, log level, ...) from configuration — no flags are required.

## Configuration

Configuration is layered, in increasing precedence:

1. `configs/base.yaml` — defaults shared by every environment.
2. `configs/{ENVIRONMENT}.yaml` — overrides for `development` / `testing` / `production`.
3. Environment variables (and `.env`), prefixed `FTIP_` with `__` as the nested delimiter, e.g. `FTIP_API__PORT=9000`.

Select the active environment via:

```bash
export ENVIRONMENT=production   # development (default) | testing | production
export CONFIG_DIR=configs
```

Access settings anywhere in the codebase via:

```python
from src.config import get_settings

settings = get_settings()
print(settings.api.port, settings.detection.confidence_threshold)
```

## Development Guide

```bash
# Format
poetry run black src tests scripts

# Lint
poetry run ruff check src tests scripts --fix

# Type-check
poetry run mypy src

# Run the full pre-commit pipeline
poetry run pre-commit run --all-files
```

## Testing

```bash
poetry run pytest                     # full suite with coverage
poetry run pytest -m unit             # unit tests only
poetry run pytest -m integration      # integration tests only
poetry run pytest -m performance      # performance regression guards only
```

Coverage HTML reports are written to `outputs/reports/coverage/`.

## Docker

```bash
docker compose up --build
```

This starts the API on `:8000` and the dashboard on `:8501`, sharing the `data/`, `models/`, `outputs/`, and `logs/` volumes.

## Roadmap

- [x] **Phase 1 — Foundation:** configuration, logging, exceptions, FastAPI, Streamlit shell, schemas, abstract interfaces, DevOps.
- [x] **Phase 2 — Detection:** Ultralytics YOLOv8 player/goalkeeper/referee/ball detector, annotation engine, video/image detection services, JSON/CSV export, async job API, dashboard workbench.
- [ ] **Phase 3 — Tracking:** ByteTrack multi-object tracking with team-side assignment.
- [ ] **Phase 4 — Homography:** pitch calibration and pixel-to-pitch coordinate mapping.
- [ ] **Phase 5 — Formation:** clustering-based tactical line/formation inference.
- [ ] **Phase 6 — Analytics:** possession, speed/distance, heatmaps.
- [ ] **Phase 7 — Visualization & Reporting:** mplsoccer/Plotly visual layer, exportable reports.

## Contribution Guide

1. Fork the repository and create a feature branch.
2. Install pre-commit hooks: `poetry run pre-commit install`.
3. Write tests for new behavior (`tests/unit` and/or `tests/integration`).
4. Ensure `pytest`, `ruff`, and `black --check` all pass locally.
5. Open a pull request describing the change and its motivation.

## License

Distributed under the [MIT License](LICENSE).

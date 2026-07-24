# ⚽ Football Tactical Intelligence Platform

Production-grade AI platform for extracting tactical intelligence from football match footage — object detection, multi-object tracking, pitch calibration, formation inference, and match analytics — built with a clean, layered architecture.

> **Status:** Phase 1 — production foundation (configuration, logging, exceptions, API, dashboard, schemas, abstract domain interfaces). Computer-vision algorithms (detection/tracking/formation/homography/analytics) ship in subsequent phases on top of this foundation.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Folder Structure](#folder-structure)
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

- **Layered, SOLID architecture** — presentation (FastAPI + Streamlit), domain (abstract interfaces + schemas), utilities, and configuration are strictly separated.
- **Configuration-driven** — every threshold, path, port, and model name is sourced from YAML + environment variables via Pydantic Settings. Nothing is hardcoded.
- **Multi-environment support** — `development`, `testing`, and `production` configurations, deep-merged over a shared `base.yaml`.
- **Centralized exception hierarchy** — every domain failure mode (`ConfigurationError`, `ModelLoadError`, `TrackingError`, ...) is a typed exception with structured context and automatic logging.
- **Production logging** — Loguru-backed console + rotating file + dedicated error-file sinks, fully configurable.
- **FastAPI service layer** — application factory, versioned routers, CORS, request/response logging middleware, centralized error handling, OpenAPI/Swagger docs.
- **Streamlit dashboard shell** — multipage app (Home, Upload, Analysis, Visualization, Settings, About) with a shared sidebar, dark-mode-ready theming, and reusable components.
- **Typed data contracts** — Pydantic v2 schemas for players, the ball, frames, detections, tracks, formations, matches, and analytics.
- **Abstract domain interfaces** — `Detector`, `Tracker`, `FormationDetector`, `AnalyticsEngine`, `VideoProcessor`, `ReportGenerator`, `Visualizer` define the contracts concrete CV implementations will satisfy.
- **Full DevOps setup** — Poetry, Docker/Docker Compose, GitHub Actions CI, Black, Ruff, pre-commit, Pytest with unit/integration/performance suites.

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
football-tactical-intelligence/
├── app/                    # Reserved for future top-level orchestration entrypoints
├── configs/                # YAML configuration (base + per-environment overrides)
├── data/                   # raw/ processed/ sample/ match footage and derived data
├── docs/                   # Architecture decision records, diagrams, design docs
├── models/weights/         # Downloaded/trained model weight files
├── notebooks/              # Exploratory data analysis / research notebooks
├── outputs/reports/        # Generated reports (PDF/HTML exports)
├── logs/                   # Rotating application log files
├── src/
│   ├── api/                # FastAPI app factory, middleware, routers, DI
│   ├── analytics/          # (Phase 2) match analytics engine implementation
│   ├── config/             # YAML loader + Pydantic Settings schema
│   ├── core/interfaces/    # Abstract interfaces (ports) for the domain
│   ├── dashboard/          # Streamlit app, pages, components, theming
│   ├── detection/          # (Phase 2) YOLO-based object detector implementation
│   ├── tracking/           # (Phase 2) ByteTrack multi-object tracker implementation
│   ├── formation/          # (Phase 2) clustering-based formation detector
│   ├── homography/         # (Phase 2) pitch calibration / perspective transform
│   ├── visualization/      # (Phase 2) overlay rendering, pitch plots, charts
│   ├── exceptions/         # Centralized exception hierarchy
│   ├── repositories/       # (Phase 2) persistence abstractions
│   ├── schemas/            # Pydantic data models
│   ├── services/           # (Phase 2) use-case orchestration
│   └── utils/              # Logging, filesystem, video, image, timing, validators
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

Every domain package not yet implemented (`detection`, `tracking`, `formation`, `homography`, `visualization`, `analytics`, `services`, `repositories`) contains a documented `__init__.py` explaining its future responsibility and which abstract interface it will implement — intentionally without placeholder logic.

## Installation

**Prerequisites:** Python 3.12, [Poetry](https://python-poetry.org/), Docker (optional).

```bash
git clone https://github.com/<your-username>/football-tactical-intelligence.git
cd football-tactical-intelligence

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
- [ ] **Phase 2 — Detection:** Ultralytics YOLO player/ball/referee detector + Supervision post-processing.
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

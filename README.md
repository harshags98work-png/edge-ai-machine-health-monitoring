# Edge AI Machine Health Monitoring System

[![CI](https://github.com/harshags98work-png/edge-ai-machine-health-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/harshags98work-png/edge-ai-machine-health-monitoring/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

I built this project to demonstrate how machine-health analytics can run near industrial equipment instead of sending every raw sensor reading to a central service. A simulated motor produces temperature, vibration, current, and RPM data; the edge agent converts readings into fixed windows, runs a TensorFlow Lite classifier locally, and publishes only health summaries through MQTT.

The repository includes a reproducibly trained 3.3 KB model for validating the complete pipeline. Its evaluation uses deterministic synthetic telemetry and does not represent expected performance on real machinery.

## What it demonstrates

- Temperature, vibration, current, and RPM sensor simulation
- Local EWMA filtering, fixed 32-sample edge windows, and eight versioned features
- Local TensorFlow Lite inference with model-metadata and SHA-256 validation
- Healthy, warning, and critical machine-health classifications
- MQTT summary publication while local inference remains independent of broker availability
- PostgreSQL storage through a separate cloud-ingestion service
- FastAPI history, fleet metrics, health checks, and a live dashboard
- Docker Compose deployment and automated model-contract tests

## Architecture

```mermaid
flowchart LR
    Equipment[Motor / pump simulator] --> Sensors[Four sensor channels]
    Sensors --> Window[Edge filtering and 32-sample window]
    Window --> Features[Eight statistical features]
    Features --> Model[TensorFlow Lite model]
    Model --> Decision[Local health result]
    Decision -->|Summaries only| MQTT[MQTT broker]
    MQTT --> Ingestor[Cloud ingestion service]
    Ingestor --> DB[(PostgreSQL)]
    DB --> API[FastAPI and dashboard]
```

The edge agent never needs the API or PostgreSQL to make a health decision. Network failure can interrupt publication, but it does not stop sensor collection or inference.

## Run the complete demonstration

Requirements: Docker Desktop with Docker Compose.

```bash
git clone https://github.com/harshags98work-png/edge-ai-machine-health-monitoring.git
cd edge-ai-machine-health-monitoring
cp .env.example .env
docker compose up --build
```

Open:

- Dashboard: [http://localhost:8000/dashboard](http://localhost:8000/dashboard)
- API documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health/live](http://localhost:8000/health/live)

The simulator cycles through healthy, warning, and critical operating regimes. The edge agent publishes one overlapping-window summary every eight samples after its first window fills.

Stop the stack with `docker compose down`. Add `-v` only when you intentionally want to remove PostgreSQL data.

## Model contract

The runtime verifies all of the following before inference:

- Exact feature names and order
- EWMA filter name and smoothing factor
- Normalization mean and scale
- Class order
- Window size and model version
- SHA-256 digest of the `.tflite` file

The committed evaluation contains 300 held-out synthetic windows and reports 100% classification accuracy because the three generated operating regimes are deliberately well separated. This proves the software and conversion path, not real-world diagnostic accuracy. See [the model card](docs/model-card.md).

## Local development

Use Python 3.11 or 3.12 for the LiteRT runtime.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,edge]'
ruff check .
pytest --cov=edge_health
```

Retraining requires the larger TensorFlow development dependency:

```bash
python -m pip install -e '.[dev,training]'
python training/train_model.py
```

## Raspberry Pi and Jetson targets

The application uses the LiteRT interpreter API intended for Linux edge devices. The container and code are architecture-neutral, but this repository has not been benchmarked on a Raspberry Pi or Jetson Nano. Device-specific sensor buses, JetPack compatibility, GPIO, power modes, and latency measurements remain deployment work. See [edge deployment notes](docs/edge-deployment.md).

## Repository guide

```text
src/edge_health/   Edge agent, inference, MQTT, ingestion, API, and dashboard
models/            TFLite artifact, feature metadata, and synthetic evaluation
training/          Deterministic data generation, training, conversion, and evaluation
tests/             Feature, model, edge-summary, ingestion, storage, and API tests
docs/              Architecture, decisions, model card, deployment, and evidence
mosquitto/         Local MQTT broker configuration
```

## Current limitations

This is a portfolio-scale simulation. It does not read physical sensors, control equipment, predict remaining useful life, guarantee MQTT delivery, or prove performance on Raspberry Pi, Jetson, or factory data. The health classifications are advisory and never issue machine-control commands.

## License

MIT License. Dependencies remain subject to their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).

# Project Evidence

| Claim | Evidence |
|---|---|
| Simulates four equipment signals | `EquipmentSimulator` and feature tests |
| Filters sensor readings locally | `EwmaSensorFilter` used by the edge agent |
| Performs local window analytics | `WindowFeatureExtractor` and edge agent |
| Runs a TensorFlow Lite classifier | Committed model and three-class interpreter tests |
| Validates model and preprocessing versions | Metadata and SHA-256 checks |
| Publishes summarized results through MQTT | Publisher and edge-summary schema |
| Stores cloud history in PostgreSQL | Ingestor, SQLAlchemy model, and Compose database |
| Exposes history and health metrics | FastAPI endpoints and API tests |
| Runs as a containerized multi-service demo | Compose file and container CI job |

## Future claims requiring evidence

- Physical Raspberry Pi or Jetson deployment
- Real sensor or machine integration
- Predictive-maintenance lead time or remaining useful life
- Measured latency, power, accuracy, or false-alert rate on target hardware
- Guaranteed delivery during network outages

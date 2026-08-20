# Testing Strategy

- Filtering and feature tests verify EWMA behavior, window size, shape, dtype, and expected sensor ranges.
- Model-contract tests validate artifact presence, metadata scope, and SHA-256 linkage.
- LiteRT tests classify independent healthy, warning, and critical windows through the committed model.
- Edge-summary tests verify that MQTT payloads contain summaries and model context rather than raw windows.
- Ingestion tests validate MQTT JSON conversion into a database record.
- API tests verify history, fleet metrics, health, and dashboard delivery.
- CI runs the suite using the standalone LiteRT runtime and builds all Compose services.

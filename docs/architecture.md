# Architecture

## Edge responsibility

The edge process collects readings, smooths each channel with an exponentially weighted moving average (EWMA), creates fixed windows, extracts features, validates the model contract, performs inference, and decides what summary to publish. Raw sample arrays do not leave the edge process.

## Cloud responsibility

The MQTT ingestor validates summaries and persists them to PostgreSQL. FastAPI reads the durable history and calculates fleet metrics. Neither service participates in the local inference decision.

## Data reduction

Each reading is filtered with an EWMA smoothing factor of 0.35. Every 32 filtered samples become eight features: mean and standard deviation for temperature, vibration, current, and RPM. After the first full window, the demo publishes an overlapping summary every eight new samples.

## Failure boundaries

- A missing or modified model fails the edge agent before inference.
- Broker failure is logged; sensor collection and inference continue.
- Invalid MQTT JSON is rejected and logged by the ingestor.
- Database failure affects cloud history but not the local edge result.

The current publisher has no durable outbox, so messages can be lost during an outage. Adding disk-backed buffering and acknowledgement tracking is a future milestone.

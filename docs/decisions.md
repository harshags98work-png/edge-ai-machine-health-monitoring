# Design Decisions

## Summaries instead of raw streams

Publishing one window summary demonstrates the reason to use an edge device: reduce network traffic and keep decisions available during cloud outages.

## Versioned model contract

A `.tflite` file alone does not define correct preprocessing. Metadata and a digest prevent silent feature-order, normalization, or artifact mismatches.

## Separate MQTT ingestion

The edge agent has no database credentials. A cloud-side subscriber validates and stores the message, keeping edge and cloud responsibilities clear.

## No machine control

The system reports health states only. Monitoring code is not a safety-rated controller and does not stop or actuate equipment.

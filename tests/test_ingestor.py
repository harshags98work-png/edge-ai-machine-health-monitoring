from datetime import UTC, datetime
from uuid import uuid4

from edge_health.domain import MachineSummary
from edge_health.ingestor import record_from_payload


def sample_summary() -> MachineSummary:
    return MachineSummary(
        id=str(uuid4()),
        machine_id="motor-1",
        observed_at=datetime.now(UTC),
        sensor_source="simulator",
        window_size=32,
        temperature_mean_c=55,
        vibration_rms_g=0.4,
        current_mean_a=3.2,
        rpm_mean=1750,
        health_state="healthy",
        anomaly_score=0.02,
        probabilities={"healthy": 0.98, "warning": 0.015, "critical": 0.005},
        inference_time_ms=0.1,
        model_version="test",
        model_sha256="a" * 64,
    )


def test_mqtt_payload_converts_to_database_record() -> None:
    summary = sample_summary()
    record = record_from_payload(summary.model_dump_json().encode())
    assert record.id == summary.id
    assert record.machine_id == "motor-1"
    assert record.health_state == "healthy"

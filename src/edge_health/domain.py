from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class HealthState(StrEnum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"


class SensorReading(BaseModel):
    timestamp: datetime
    machine_id: str
    source: str
    temperature_c: float
    vibration_rms_g: float
    current_a: float
    rpm: float


class InferenceResult(BaseModel):
    state: HealthState
    anomaly_score: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    inference_time_ms: float
    model_version: str
    model_sha256: str


class MachineSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    machine_id: str
    observed_at: datetime
    sensor_source: str
    window_size: int
    temperature_mean_c: float
    vibration_rms_g: float
    current_mean_a: float
    rpm_mean: float
    health_state: str
    anomaly_score: float
    probabilities: dict[str, float]
    inference_time_ms: float
    model_version: str
    model_sha256: str


class FleetMetrics(BaseModel):
    total_windows: int
    healthy: int
    warning: int
    critical: int
    machines: int
    latest_state: str | None

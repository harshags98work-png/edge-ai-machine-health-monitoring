import json
from pathlib import Path

import pytest

from edge_health.domain import HealthState
from edge_health.features import WindowFeatureExtractor
from edge_health.filters import EwmaSensorFilter
from edge_health.inference import ModelContractError, TFLiteHealthScorer
from edge_health.simulator import EquipmentSimulator

MODEL = Path("models/machine_health.tflite")
METADATA = Path("models/model_metadata.json")


@pytest.mark.parametrize("state", list(HealthState))
def test_committed_tflite_model_classifies_synthetic_regime(state: HealthState) -> None:
    simulator = EquipmentSimulator("test", seed=100 + list(HealthState).index(state))
    extractor = WindowFeatureExtractor(32)
    sensor_filter = EwmaSensorFilter()
    for reading in simulator.window(state, 32):
        extractor.add(sensor_filter.apply(reading))

    result = TFLiteHealthScorer(MODEL, METADATA, expected_window_size=32).predict(
        extractor.extract()
    )

    assert result.state == state
    assert result.probabilities[state] > 0.90
    assert result.inference_time_ms >= 0


def test_metadata_records_synthetic_scope() -> None:
    metadata = json.loads(METADATA.read_text())
    evaluation = json.loads(Path("models/evaluation.json").read_text())
    assert metadata["training_source"] == "deterministic synthetic motor telemetry"
    assert evaluation["scope"] == "synthetic pipeline validation only"
    assert evaluation["model_sha256"] == metadata["model_sha256"]


def test_missing_artifact_is_rejected() -> None:
    with pytest.raises(ModelContractError):
        TFLiteHealthScorer("missing.tflite", METADATA, expected_window_size=32)


def test_window_contract_mismatch_is_rejected() -> None:
    with pytest.raises(ModelContractError, match="window size"):
        TFLiteHealthScorer(MODEL, METADATA, expected_window_size=16)

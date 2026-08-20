from edge_health.config import Settings
from edge_health.domain import HealthState
from edge_health.edge_agent import build_summary
from edge_health.features import WindowFeatureExtractor
from edge_health.filters import EwmaSensorFilter
from edge_health.inference import TFLiteHealthScorer
from edge_health.simulator import EquipmentSimulator


def test_edge_summary_contains_only_window_statistics_and_model_context() -> None:
    settings = Settings(machine_id="motor-test", window_size=32)
    extractor = WindowFeatureExtractor(32)
    sensor_filter = EwmaSensorFilter()
    simulator = EquipmentSimulator(settings.machine_id, seed=12)
    for reading in simulator.window(HealthState.WARNING, 32):
        extractor.add(sensor_filter.apply(reading))
    scorer = TFLiteHealthScorer(
        "models/machine_health.tflite", "models/model_metadata.json", expected_window_size=32
    )

    summary = build_summary(settings, extractor, scorer)

    assert summary.machine_id == "motor-test"
    assert summary.health_state == HealthState.WARNING
    assert summary.sensor_source == "simulator"
    assert summary.window_size == 32

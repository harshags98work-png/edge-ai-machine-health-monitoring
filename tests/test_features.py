import numpy as np
import pytest

from edge_health.domain import HealthState
from edge_health.features import FEATURE_NAMES, WindowFeatureExtractor
from edge_health.filters import EwmaSensorFilter
from edge_health.simulator import EquipmentSimulator


def test_feature_contract_and_window() -> None:
    extractor = WindowFeatureExtractor(8)
    simulator = EquipmentSimulator("test", seed=7)
    for reading in simulator.window(HealthState.HEALTHY, 8):
        extractor.add(reading)
    features = extractor.extract()

    assert features.shape == (len(FEATURE_NAMES),)
    assert features.dtype == np.float32
    assert 50 < features[0] < 60
    assert 0.2 < features[2] < 0.5
    assert 1600 < features[6] < 1850


def test_incomplete_window_is_rejected() -> None:
    extractor = WindowFeatureExtractor(4)
    with pytest.raises(RuntimeError, match="not full"):
        extractor.extract()


def test_too_small_window_is_rejected() -> None:
    with pytest.raises(ValueError):
        WindowFeatureExtractor(3)


def test_ewma_filter_reduces_a_step_change() -> None:
    simulator = EquipmentSimulator("test", seed=11)
    sensor_filter = EwmaSensorFilter(alpha=0.25)
    initial = simulator.window(HealthState.HEALTHY, 1)[0]
    changed = simulator.window(HealthState.CRITICAL, 1)[0]

    assert sensor_filter.apply(initial) == initial
    filtered = sensor_filter.apply(changed)

    assert initial.temperature_c < filtered.temperature_c < changed.temperature_c
    assert initial.vibration_rms_g < filtered.vibration_rms_g < changed.vibration_rms_g


def test_ewma_filter_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        EwmaSensorFilter(alpha=0)

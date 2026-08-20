from collections import deque

import numpy as np

from edge_health.domain import SensorReading

FEATURE_NAMES = [
    "temperature_mean_c",
    "temperature_std_c",
    "vibration_mean_g",
    "vibration_std_g",
    "current_mean_a",
    "current_std_a",
    "rpm_mean",
    "rpm_std",
]


class WindowFeatureExtractor:
    def __init__(self, window_size: int) -> None:
        if window_size < 4:
            raise ValueError("window_size must be at least 4")
        self.window_size = window_size
        self._readings: deque[SensorReading] = deque(maxlen=window_size)

    def add(self, reading: SensorReading) -> bool:
        self._readings.append(reading)
        return len(self._readings) == self.window_size

    def extract(self) -> np.ndarray:
        if len(self._readings) != self.window_size:
            raise RuntimeError("feature window is not full")
        values = np.array(
            [[r.temperature_c, r.vibration_rms_g, r.current_a, r.rpm] for r in self._readings],
            dtype=np.float32,
        )
        means = values.mean(axis=0)
        standard_deviations = values.std(axis=0)
        return np.array(
            [
                means[0],
                standard_deviations[0],
                means[1],
                standard_deviations[1],
                means[2],
                standard_deviations[2],
                means[3],
                standard_deviations[3],
            ],
            dtype=np.float32,
        )

    @property
    def latest(self) -> SensorReading:
        if not self._readings:
            raise RuntimeError("feature window is empty")
        return self._readings[-1]

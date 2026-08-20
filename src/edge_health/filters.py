from edge_health.domain import SensorReading

FILTER_ALPHA = 0.35
FILTER_SPEC = {"name": "ewma", "alpha": FILTER_ALPHA}


class EwmaSensorFilter:
    """Smooth each sensor channel while retaining the reading's identity fields."""

    def __init__(self, alpha: float = FILTER_ALPHA) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in the interval (0, 1]")
        self.alpha = alpha
        self._previous: SensorReading | None = None

    def apply(self, reading: SensorReading) -> SensorReading:
        if self._previous is None:
            filtered = reading.model_copy()
        else:
            previous = self._previous
            filtered = reading.model_copy(
                update={
                    "temperature_c": self._blend(reading.temperature_c, previous.temperature_c),
                    "vibration_rms_g": self._blend(
                        reading.vibration_rms_g, previous.vibration_rms_g
                    ),
                    "current_a": self._blend(reading.current_a, previous.current_a),
                    "rpm": self._blend(reading.rpm, previous.rpm),
                }
            )
        self._previous = filtered
        return filtered

    def _blend(self, current: float, previous: float) -> float:
        return self.alpha * current + (1 - self.alpha) * previous

from datetime import UTC, datetime

import numpy as np

from edge_health.domain import HealthState, SensorReading

REGIMES = {
    HealthState.HEALTHY: (55.0, 0.35, 3.2, 1760.0),
    HealthState.WARNING: (74.0, 1.15, 4.6, 1580.0),
    HealthState.CRITICAL: (94.0, 2.55, 6.7, 1210.0),
}
SPREADS = {
    HealthState.HEALTHY: (1.5, 0.08, 0.15, 25.0),
    HealthState.WARNING: (2.8, 0.20, 0.30, 55.0),
    HealthState.CRITICAL: (4.0, 0.45, 0.55, 95.0),
}


class EquipmentSimulator:
    def __init__(self, machine_id: str, seed: int = 42, regime_samples: int = 80) -> None:
        self.machine_id = machine_id
        self._rng = np.random.default_rng(seed)
        self._regime_samples = regime_samples
        self._sequence = 0

    @property
    def expected_state(self) -> HealthState:
        states = list(HealthState)
        return states[(self._sequence // self._regime_samples) % len(states)]

    def read(self, state: HealthState | None = None) -> SensorReading:
        selected = state or self.expected_state
        means = REGIMES[selected]
        spreads = SPREADS[selected]
        values = [
            self._rng.normal(mean, spread) for mean, spread in zip(means, spreads, strict=True)
        ]
        self._sequence += 1
        return SensorReading(
            timestamp=datetime.now(UTC),
            machine_id=self.machine_id,
            source="simulator",
            temperature_c=values[0],
            vibration_rms_g=max(values[1], 0),
            current_a=max(values[2], 0),
            rpm=max(values[3], 0),
        )

    def window(self, state: HealthState, size: int) -> list[SensorReading]:
        return [self.read(state) for _ in range(size)]

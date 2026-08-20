import logging
import time
from uuid import uuid4

from edge_health.config import Settings
from edge_health.domain import MachineSummary
from edge_health.features import WindowFeatureExtractor
from edge_health.filters import EwmaSensorFilter
from edge_health.inference import TFLiteHealthScorer
from edge_health.messaging import MqttSummaryPublisher
from edge_health.simulator import EquipmentSimulator

logger = logging.getLogger(__name__)


def build_summary(
    settings: Settings,
    extractor: WindowFeatureExtractor,
    scorer: TFLiteHealthScorer,
) -> MachineSummary:
    features = extractor.extract()
    inference = scorer.predict(features)
    return MachineSummary(
        id=str(uuid4()),
        machine_id=settings.machine_id,
        observed_at=extractor.latest.timestamp,
        sensor_source=extractor.latest.source,
        window_size=extractor.window_size,
        temperature_mean_c=round(float(features[0]), 4),
        vibration_rms_g=round(float(features[2]), 4),
        current_mean_a=round(float(features[4]), 4),
        rpm_mean=round(float(features[6]), 4),
        health_state=inference.state,
        anomaly_score=inference.anomaly_score,
        probabilities=inference.probabilities,
        inference_time_ms=inference.inference_time_ms,
        model_version=inference.model_version,
        model_sha256=inference.model_sha256,
    )


def main() -> None:
    settings = Settings()
    if settings.sensor_source != "simulator":
        raise SystemExit("Only the simulator source is implemented in this repository")
    simulator = EquipmentSimulator(settings.machine_id)
    sensor_filter = EwmaSensorFilter()
    extractor = WindowFeatureExtractor(settings.window_size)
    scorer = TFLiteHealthScorer(
        settings.model_path,
        settings.model_metadata_path,
        expected_window_size=settings.window_size,
    )
    publisher = MqttSummaryPublisher(
        settings.mqtt_host, settings.mqtt_port, settings.mqtt_topic_prefix
    )
    sample_count = 0
    try:
        while True:
            reading = sensor_filter.apply(simulator.read())
            ready = extractor.add(reading)
            sample_count += 1
            if ready and sample_count % settings.publish_every_samples == 0:
                summary = build_summary(settings, extractor, scorer)
                published = publisher.publish(summary)
                logger.info(
                    "machine=%s state=%s score=%.3f mqtt=%s",
                    summary.machine_id,
                    summary.health_state,
                    summary.anomaly_score,
                    "published" if published else "unavailable",
                )
            time.sleep(settings.sample_interval_seconds)
    finally:
        publisher.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

import logging
import time

import paho.mqtt.client as mqtt
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from edge_health.config import Settings
from edge_health.domain import MachineSummary
from edge_health.storage import Base, SummaryRecord

logger = logging.getLogger(__name__)


def record_from_payload(payload: bytes) -> SummaryRecord:
    summary = MachineSummary.model_validate_json(payload)
    return SummaryRecord(**summary.model_dump())


def main() -> None:
    settings = Settings()
    engine = create_engine(settings.database_url_sync, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="health-cloud-ingestor")

    def on_connect(
        connected_client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        del userdata, flags, properties
        if reason_code == 0:
            connected_client.subscribe(f"{settings.mqtt_topic_prefix}/+/health", qos=1)

    def on_message(
        connected_client: mqtt.Client,
        userdata: object,
        message: mqtt.MQTTMessage,
    ) -> None:
        del connected_client, userdata
        try:
            record = record_from_payload(message.payload)
            with Session(engine) as session:
                session.merge(record)
                session.commit()
        except Exception:
            logger.exception("Failed to store MQTT health summary")

    client.on_connect = on_connect
    client.on_message = on_message
    while True:
        try:
            client.connect(settings.mqtt_host, settings.mqtt_port, keepalive=30)
            client.loop_forever()
        except OSError as error:
            logger.warning("MQTT connection unavailable: %s", error)
            time.sleep(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()

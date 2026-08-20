import json
import logging

import paho.mqtt.client as mqtt

from edge_health.domain import MachineSummary

logger = logging.getLogger(__name__)


class MqttSummaryPublisher:
    def __init__(self, host: str, port: int, topic_prefix: str) -> None:
        self._host = host
        self._port = port
        self._topic_prefix = topic_prefix
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="edge-health-agent")
        self._connected = False

    def _connect(self) -> bool:
        if self._connected:
            return True
        try:
            self._client.connect(self._host, self._port, keepalive=30)
            self._client.loop_start()
            self._connected = True
        except OSError as error:
            logger.warning("MQTT broker unavailable; local inference continues: %s", error)
        return self._connected

    def publish(self, summary: MachineSummary) -> bool:
        if not self._connect():
            return False
        topic = f"{self._topic_prefix}/{summary.machine_id}/health"
        information = self._client.publish(
            topic, json.dumps(summary.model_dump(mode="json")), qos=1
        )
        return information.rc == mqtt.MQTT_ERR_SUCCESS

    def close(self) -> None:
        if self._connected:
            self._client.loop_stop()
            self._client.disconnect()

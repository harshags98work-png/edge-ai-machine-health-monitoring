from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    machine_id: str = "motor-demo-01"
    sensor_source: str = "simulator"
    sample_interval_seconds: float = 0.20
    window_size: int = 32
    publish_every_samples: int = 8
    model_path: str = "models/machine_health.tflite"
    model_metadata_path: str = "models/model_metadata.json"
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "machines"
    database_url: str = "sqlite+aiosqlite:///./edge-health.db"
    database_url_sync: str = "sqlite:///./edge-health.db"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

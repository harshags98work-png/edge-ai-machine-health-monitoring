from httpx import AsyncClient

from edge_health.domain import HealthState
from tests.test_ingestor import sample_summary


async def test_history_and_metrics(app, client: AsyncClient) -> None:
    summary = sample_summary()
    await app.state.repository.add(summary)
    critical = summary.model_copy(
        update={"id": "critical-id", "health_state": HealthState.CRITICAL, "anomaly_score": 0.99}
    )
    await app.state.repository.add(critical)

    history = await client.get("/api/v1/summaries")
    metrics = await client.get("/api/v1/metrics")

    assert history.status_code == 200
    assert len(history.json()) == 2
    assert metrics.json()["total_windows"] == 2
    assert metrics.json()["healthy"] == 1
    assert metrics.json()["critical"] == 1


async def test_health_and_dashboard(client: AsyncClient) -> None:
    assert (await client.get("/health/live")).json() == {"status": "ok"}
    assert "EdgePulse" in (await client.get("/dashboard")).text

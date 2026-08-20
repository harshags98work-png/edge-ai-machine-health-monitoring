from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from edge_health import __version__
from edge_health.config import Settings
from edge_health.domain import FleetMetrics, MachineSummary
from edge_health.storage import SummaryRepository, build_database, create_schema

dashboard_path = Path(__file__).resolve().parent / "static" / "dashboard.html"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    engine, session_factory = build_database(settings.database_url)
    repository = SummaryRepository(session_factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await create_schema(engine)
        yield
        await engine.dispose()

    app = FastAPI(
        title="Edge Machine Health API",
        version=__version__,
        description="Summarized edge inference results and machine-health history.",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.repository = repository

    @app.get("/", include_in_schema=False)
    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(dashboard_path)

    @app.get("/health/live", tags=["health"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/summaries", response_model=list[MachineSummary])
    async def summaries(limit: int = Query(100, ge=1, le=1000)) -> list[MachineSummary]:
        return await repository.recent(limit)

    @app.get("/api/v1/metrics", response_model=FleetMetrics)
    async def metrics() -> FleetMetrics:
        return await repository.metrics()

    return app


app = create_app()

from collections.abc import AsyncIterator

import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from edge_health.api import create_app
from edge_health.config import Settings
from edge_health.storage import create_schema


@pytest_asyncio.fixture
async def app(tmp_path):
    settings = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path / 'health.db'}")
    application = create_app(settings)
    await create_schema(application.state.engine)
    yield application
    await application.state.engine.dispose()


@pytest_asyncio.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

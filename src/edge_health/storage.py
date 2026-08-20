from collections import Counter
from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, desc, func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from edge_health.domain import FleetMetrics, MachineSummary


class Base(DeclarativeBase):
    pass


class SummaryRecord(Base):
    __tablename__ = "machine_summaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(64), index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    sensor_source: Mapped[str] = mapped_column(String(32))
    window_size: Mapped[int] = mapped_column(Integer)
    temperature_mean_c: Mapped[float] = mapped_column(Float)
    vibration_rms_g: Mapped[float] = mapped_column(Float)
    current_mean_a: Mapped[float] = mapped_column(Float)
    rpm_mean: Mapped[float] = mapped_column(Float)
    health_state: Mapped[str] = mapped_column(String(16), index=True)
    anomaly_score: Mapped[float] = mapped_column(Float)
    probabilities: Mapped[dict[str, float]] = mapped_column(JSON)
    inference_time_ms: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    model_sha256: Mapped[str] = mapped_column(String(64))


def build_database(
    url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(url, pool_pre_ping=True)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


class SummaryRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def add(self, summary: MachineSummary) -> MachineSummary:
        record = SummaryRecord(**summary.model_dump())
        async with self._factory() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)
        return MachineSummary.model_validate(record)

    async def recent(self, limit: int = 100) -> list[MachineSummary]:
        async with self._factory() as session:
            rows = await session.scalars(
                select(SummaryRecord).order_by(desc(SummaryRecord.observed_at)).limit(limit)
            )
            return [MachineSummary.model_validate(row) for row in rows]

    async def metrics(self) -> FleetMetrics:
        async with self._factory() as session:
            total = await session.scalar(select(func.count()).select_from(SummaryRecord)) or 0
            states = (
                await session.execute(
                    select(SummaryRecord.health_state, func.count()).group_by(
                        SummaryRecord.health_state
                    )
                )
            ).all()
            machines = await session.scalar(
                select(func.count(func.distinct(SummaryRecord.machine_id)))
            )
            latest = await session.scalar(
                select(SummaryRecord.health_state)
                .order_by(desc(SummaryRecord.observed_at))
                .limit(1)
            )
        counts = Counter({state: count for state, count in states})
        return FleetMetrics(
            total_windows=total,
            healthy=counts["healthy"],
            warning=counts["warning"],
            critical=counts["critical"],
            machines=machines or 0,
            latest_state=latest,
        )

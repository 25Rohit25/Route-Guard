"""Async database engine, schema initialization, and tenant-scoped ledger queries."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import PricingConfig
from app.db.models import Base, PricingVersion, UsageRecord


class Database:
    """Thin async wrapper around SQLAlchemy engine and session factory."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url
        self._engine: AsyncEngine = create_async_engine(database_url, future=True)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    async def init_schema(self, pricing: PricingConfig | None = None) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        if pricing is not None:
            async with self.session() as session:
                existing = await session.get(PricingVersion, pricing.version)
                if existing is None:
                    session.add(
                        PricingVersion(
                            version=pricing.version,
                            currency=pricing.currency,
                            is_placeholder=pricing.is_placeholder,
                            notes=pricing.notes,
                        )
                    )
                    await session.commit()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._session_factory() as session:
            yield session

    async def ping(self) -> bool:
        try:
            async with self._engine.connect() as conn:
                await conn.execute(select(1))
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self._engine.dispose()

    async def insert_usage_record(self, record: dict[str, Any]) -> None:
        async with self.session() as session:
            session.add(UsageRecord(**record))
            await session.commit()

    async def get_usage_summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Aggregate usage metrics, strictly scoped by `tenant_id` when supplied."""
        stmt = select(UsageRecord)
        if tenant_id is not None:
            stmt = stmt.where(UsageRecord.tenant_id == tenant_id)

        async with self.session() as session:
            rows = (await session.execute(stmt)).scalars().all()

        total = len(rows)
        cache_hits = sum(1 for r in rows if r.cache_status == "HIT")
        cache_misses = sum(1 for r in rows if r.cache_status == "MISS")
        cache_bypasses = sum(1 for r in rows if r.cache_status == "BYPASS")
        error_count = sum(1 for r in rows if r.status_code >= 400)
        input_tokens = sum(r.input_tokens for r in rows)
        output_tokens = sum(r.output_tokens for r in rows)
        total_cost = round(sum(r.actual_cost_usd for r in rows), 6)
        total_baseline = round(sum(r.baseline_cost_usd for r in rows), 6)
        savings = round(total_baseline - total_cost, 6)
        savings_pct = round((savings / total_baseline) * 100.0, 2) if total_baseline > 0 else None

        model_dist: dict[str, int] = {}
        pricing_versions: set[str] = set()
        for r in rows:
            model_dist[r.selected_model] = model_dist.get(r.selected_model, 0) + 1
            pricing_versions.add(r.pricing_version)

        avg_router_ms = round(sum(r.router_latency_ms for r in rows) / total, 3) if total else 0.0
        avg_e2e_ms = round(sum(r.end_to_end_latency_ms for r in rows) / total, 3) if total else 0.0

        return {
            "tenant_id": tenant_id,
            "total_requests": total,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_bypasses": cache_bypasses,
            "error_count": error_count,
            "total_input_tokens": input_tokens,
            "total_output_tokens": output_tokens,
            "total_cost_usd": total_cost,
            "total_baseline_cost_usd": total_baseline,
            "estimated_savings_usd": savings,
            "savings_percent": savings_pct,
            "pricing_versions": sorted(pricing_versions),
            "model_distribution": model_dist,
            "avg_router_latency_ms": avg_router_ms,
            "avg_end_to_end_latency_ms": avg_e2e_ms,
        }

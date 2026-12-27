"""SQLAlchemy ORM models for tenants, API keys, usage ledger, pricing, and eval records."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    daily_budget_usd: Mapped[float] = mapped_column(Float, nullable=False, default=10.0)
    budget_policy: Mapped[str] = mapped_column(String(32), nullable=False, default="reject")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    label: Mapped[str] = mapped_column(String(255), nullable=False, default="default")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class PricingVersion(Base):
    __tablename__ = "pricing_versions"

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    currency: Mapped[str] = mapped_column(String(16), nullable=False, default="USD")
    is_placeholder: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class UsageRecord(Base):
    """Durable cold-path usage and cost ledger row (one per gateway request)."""

    __tablename__ = "usage_records"
    __table_args__ = (
        Index("ix_usage_tenant_created", "tenant_id", "created_at"),
        Index("ix_usage_model_created", "selected_model", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    requested_model: Mapped[str] = mapped_column(String(128), nullable=False)
    selected_model: Mapped[str] = mapped_column(String(128), nullable=False)
    selected_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    route_name: Mapped[str] = mapped_column(String(64), nullable=False)
    route_reason: Mapped[str] = mapped_column(Text, nullable=False)
    route_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cache_status: Mapped[str] = mapped_column(String(16), nullable=False)  # HIT|MISS|BYPASS
    used_failover: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    error_category: Mapped[str | None] = mapped_column(String(64), nullable=True)

    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    usage_is_estimate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    actual_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    estimated_savings_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pricing_version: Mapped[str] = mapped_column(String(64), nullable=False)

    router_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    end_to_end_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EvaluationRecord(Base):
    """Sampled shadow or offline evaluation record."""

    __tablename__ = "evaluation_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    dataset_version: Mapped[str] = mapped_column(String(64), nullable=False, default="shadow")
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    routed_model: Mapped[str] = mapped_column(String(128), nullable=False)
    baseline_model: Mapped[str] = mapped_column(String(128), nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

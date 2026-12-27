"""Versioned token pricing, cost accounting, and atomic tenant budget enforcement."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.core.config import ModelPricing, PricingConfig

logger = logging.getLogger(__name__)

# Lua script performing atomic check-and-reserve in integer microdollars ($1 = 1_000_000).
# Returns: {allowed (1 or 0), new_spent_micro}
_RESERVE_BUDGET_LUA = """
local key = KEYS[1]
local reserve = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])

local current = tonumber(redis.call('GET', key) or '0')
if (current + reserve) > limit then
    return {0, current}
end

local updated = redis.call('INCRBY', key, reserve)
if redis.call('TTL', key) < 0 then
    redis.call('EXPIRE', key, ttl)
end
return {1, updated}
"""

_RECONCILE_BUDGET_LUA = """
local key = KEYS[1]
local delta = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])

local current = tonumber(redis.call('GET', key) or '0')
local updated = current + delta
if updated < 0 then
    updated = 0
end
redis.call('SET', key, tostring(updated), 'EX', ttl)
return updated
"""

_MICRODOLLARS_PER_USD = 1_000_000


def usd_to_micro(amount_usd: float) -> int:
    return max(0, int(round(amount_usd * _MICRODOLLARS_PER_USD)))


def micro_to_usd(amount_micro: int) -> float:
    return round(amount_micro / _MICRODOLLARS_PER_USD, 6)


def estimate_tokens_from_text(text: str) -> int:
    """Rough fallback token estimator (~4 chars/token) used only when provider usage is absent."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class CostBreakdown:
    """Computed cost and savings relative to a documented baseline model."""

    model: str
    baseline_model: str
    input_tokens: int
    output_tokens: int
    actual_cost_usd: float
    baseline_cost_usd: float
    estimated_savings_usd: float
    savings_percent: float | None  # None when baseline_cost_usd == 0
    pricing_version: str
    is_estimate: bool


@dataclass(frozen=True)
class BudgetReservation:
    """Result of checking and atomically reserving tenant budget before upstream call."""

    allowed: bool
    tenant_id: str
    reserved_usd: float
    limit_usd: float
    spent_after_usd: float | None
    remaining_usd: float | None
    reason: str
    degraded: bool = False


class BudgetExceededError(Exception):
    """Raised when a tenant has exhausted its budget under a `reject` policy."""

    def __init__(self, reservation: BudgetReservation) -> None:
        super().__init__(reservation.reason)
        self.reservation = reservation


class BudgetStoreUnavailableError(Exception):
    """Raised when the budget store cannot be reached and `fail_closed=True`."""


class CostGuard:
    """Handles token-cost calculations and atomic daily tenant budget enforcement."""

    def __init__(
        self,
        pricing: PricingConfig,
        baseline_model: str,
        redis_client: Any | None = None,
        key_prefix: str = "routeguard",
        fail_closed: bool = True,
        budget_ttl_seconds: int = 172_800,  # 48h window for daily counter retention
    ) -> None:
        self._pricing = pricing
        self._baseline_model = baseline_model
        self._redis = redis_client
        self._prefix = key_prefix
        self._fail_closed = fail_closed
        self._budget_ttl = budget_ttl_seconds
        self._lock = asyncio.Lock()
        self._memory_spent_micro: dict[str, int] = {}

    @property
    def pricing_version(self) -> str:
        return self._pricing.version

    @property
    def baseline_model(self) -> str:
        return self._baseline_model

    def _model_pricing(self, model: str) -> ModelPricing | None:
        if model in self._pricing.models:
            return self._pricing.models[model]
        return self._pricing.models.get(self._baseline_model)

    def calculate_model_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Compute USD cost using the versioned pricing table."""
        price = self._model_pricing(model)
        if price is None:
            return 0.0
        cost = (
            (max(0, input_tokens) / 1_000_000.0) * price.input_per_million
            + (max(0, output_tokens) / 1_000_000.0) * price.output_per_million
        )
        return round(cost, 8)

    def calculate_cost_breakdown(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_hit: bool = False,
        is_estimate: bool = False,
        baseline_model: str | None = None,
    ) -> CostBreakdown:
        """Compute actual cost, baseline cost, savings USD, and savings %.

        Handles `baseline_cost == 0` cleanly by setting `savings_percent = None`.
        """
        ref_model = baseline_model or self._baseline_model
        actual_cost = 0.0 if cache_hit else self.calculate_model_cost(model, input_tokens, output_tokens)
        baseline_cost = self.calculate_model_cost(ref_model, input_tokens, output_tokens)
        savings_usd = round(baseline_cost - actual_cost, 8)
        savings_pct: float | None
        if baseline_cost <= 0.0:
            savings_pct = None
        else:
            savings_pct = round((savings_usd / baseline_cost) * 100.0, 2)

        return CostBreakdown(
            model=model,
            baseline_model=ref_model,
            input_tokens=max(0, input_tokens),
            output_tokens=max(0, output_tokens),
            actual_cost_usd=actual_cost,
            baseline_cost_usd=baseline_cost,
            estimated_savings_usd=savings_usd,
            savings_percent=savings_pct,
            pricing_version=self._pricing.version,
            is_estimate=is_estimate,
        )

    def _budget_key(self, tenant_id: str, day_utc: str | None = None) -> str:
        day = day_utc or datetime.now(UTC).strftime("%Y-%m-%d")
        return f"{self._prefix}:budget:{tenant_id}:{day}"

    def estimate_reservation_usd(
        self,
        model: str,
        input_tokens: int,
        max_output_tokens: int,
    ) -> float:
        """Upper-bound pre-call cost reservation in USD."""
        return self.calculate_model_cost(model, input_tokens, max_output_tokens)

    async def reserve_budget(
        self,
        tenant_id: str,
        estimated_cost_usd: float,
        daily_limit_usd: float,
    ) -> BudgetReservation:
        """Atomically check and reserve estimated spend before calling an upstream provider."""
        reserve_micro = usd_to_micro(estimated_cost_usd)
        limit_micro = usd_to_micro(daily_limit_usd)
        key = self._budget_key(tenant_id)

        if self._redis is not None:
            try:
                allowed_raw, spent_raw = await self._redis.eval(
                    _RESERVE_BUDGET_LUA,
                    1,
                    key,
                    reserve_micro,
                    limit_micro,
                    self._budget_ttl,
                )
                allowed = int(allowed_raw) == 1
                spent_micro = int(spent_raw)
                remaining = max(0.0, micro_to_usd(limit_micro - spent_micro))
                return BudgetReservation(
                    allowed=allowed,
                    tenant_id=tenant_id,
                    reserved_usd=micro_to_usd(reserve_micro) if allowed else 0.0,
                    limit_usd=daily_limit_usd,
                    spent_after_usd=micro_to_usd(spent_micro),
                    remaining_usd=remaining,
                    reason="reserved" if allowed else "daily_budget_exceeded",
                )
            except Exception as exc:
                logger.warning("Redis budget check failed (%s)", exc.__class__.__name__)
                if self._fail_closed:
                    raise BudgetStoreUnavailableError(
                        "Budget store unavailable (fail-closed policy active)"
                    ) from exc
                return BudgetReservation(
                    allowed=True,
                    tenant_id=tenant_id,
                    reserved_usd=0.0,
                    limit_usd=daily_limit_usd,
                    spent_after_usd=None,
                    remaining_usd=None,
                    reason="budget_store_unavailable_fail_open",
                    degraded=True,
                )

        async with self._lock:
            current = self._memory_spent_micro.get(key, 0)
            if current + reserve_micro > limit_micro:
                return BudgetReservation(
                    allowed=False,
                    tenant_id=tenant_id,
                    reserved_usd=0.0,
                    limit_usd=daily_limit_usd,
                    spent_after_usd=micro_to_usd(current),
                    remaining_usd=max(0.0, micro_to_usd(limit_micro - current)),
                    reason="daily_budget_exceeded",
                )
            updated = current + reserve_micro
            self._memory_spent_micro[key] = updated
            return BudgetReservation(
                allowed=True,
                tenant_id=tenant_id,
                reserved_usd=micro_to_usd(reserve_micro),
                limit_usd=daily_limit_usd,
                spent_after_usd=micro_to_usd(updated),
                remaining_usd=max(0.0, micro_to_usd(limit_micro - updated)),
                reason="reserved",
            )

    async def reconcile_budget(
        self,
        tenant_id: str,
        reserved_usd: float,
        actual_cost_usd: float,
    ) -> float | None:
        """Adjust the tenant's budget counter from reserved estimate to actual cost."""
        delta_micro = usd_to_micro(actual_cost_usd) - usd_to_micro(reserved_usd)
        if delta_micro == 0:
            return await self.get_spent_usd(tenant_id)

        key = self._budget_key(tenant_id)
        if self._redis is not None:
            try:
                updated = await self._redis.eval(
                    _RECONCILE_BUDGET_LUA,
                    1,
                    key,
                    delta_micro,
                    self._budget_ttl,
                )
                return micro_to_usd(int(updated))
            except Exception as exc:
                logger.warning("Redis budget reconciliation failed (%s)", exc.__class__.__name__)
                return None

        async with self._lock:
            current = self._memory_spent_micro.get(key, 0)
            updated = max(0, current + delta_micro)
            self._memory_spent_micro[key] = updated
            return micro_to_usd(updated)

    async def get_spent_usd(self, tenant_id: str) -> float:
        key = self._budget_key(tenant_id)
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
                return micro_to_usd(int(raw)) if raw is not None else 0.0
            except Exception:
                return 0.0
        async with self._lock:
            return micro_to_usd(self._memory_spent_micro.get(key, 0))

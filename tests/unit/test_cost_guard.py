"""Unit tests for token pricing math, zero-baseline handling, and atomic concurrent budgets."""

import asyncio

import pytest

from app.core.config import load_pricing_config
from app.core.cost_guard import BudgetStoreUnavailableError, CostGuard


def test_cost_calculation_and_zero_baseline_handling() -> None:
    pricing = load_pricing_config("config/pricing.yaml")
    guard = CostGuard(pricing=pricing, baseline_model="strong-model")

    # 1,000 input + 1,000 output on low-cost-model: 0.00015 + 0.00060 = 0.00075
    # Baseline on strong-model: 0.0025 + 0.01 = 0.0125
    breakdown = guard.calculate_cost_breakdown("low-cost-model", 1000, 1000, cache_hit=False)
    assert abs(breakdown.actual_cost_usd - 0.00075) < 1e-9
    assert abs(breakdown.baseline_cost_usd - 0.0125) < 1e-9
    assert breakdown.savings_percent is not None
    assert abs(breakdown.savings_percent - 94.0) < 0.05
    assert breakdown.pricing_version == pricing.version

    # Zero tokens -> baseline_cost is 0 -> savings_percent must be None (undefined).
    zero = guard.calculate_cost_breakdown("low-cost-model", 0, 0, cache_hit=True)
    assert zero.baseline_cost_usd == 0.0
    assert zero.savings_percent is None


def test_concurrent_budget_reservations_do_not_overspend() -> None:
    async def _run() -> None:
        pricing = load_pricing_config("config/pricing.yaml")
        guard = CostGuard(pricing=pricing, baseline_model="strong-model")

        # Limit $1.00, 20 concurrent requests each reserving $0.20 -> exactly 5 allowed.
        results = await asyncio.gather(
            *[guard.reserve_budget("tenant-c", estimated_cost_usd=0.20, daily_limit_usd=1.00) for _ in range(20)]
        )
        allowed = sum(1 for r in results if r.allowed)
        rejected = sum(1 for r in results if not r.allowed)
        assert allowed == 5
        assert rejected == 15

        spent = await guard.get_spent_usd("tenant-c")
        assert abs(spent - 1.00) < 1e-6

        # Reconcile one request down from $0.20 to $0.05 -> spent becomes $0.85.
        updated = await guard.reconcile_budget("tenant-c", reserved_usd=0.20, actual_cost_usd=0.05)
        assert updated is not None
        assert abs(updated - 0.85) < 1e-6

    asyncio.run(_run())


def test_budget_store_failure_respects_fail_closed_and_fail_open() -> None:
    class BrokenRedis:
        async def eval(self, *_args):
            raise ConnectionError("redis offline")

    async def _run() -> None:
        pricing = load_pricing_config("config/pricing.yaml")
        closed_guard = CostGuard(pricing=pricing, baseline_model="strong-model", redis_client=BrokenRedis(), fail_closed=True)
        with pytest.raises(BudgetStoreUnavailableError):
            await closed_guard.reserve_budget("t1", 0.1, 1.0)

        open_guard = CostGuard(pricing=pricing, baseline_model="strong-model", redis_client=BrokenRedis(), fail_closed=False)
        res = await open_guard.reserve_budget("t1", 0.1, 1.0)
        assert res.allowed is True
        assert res.degraded is True

    asyncio.run(_run())

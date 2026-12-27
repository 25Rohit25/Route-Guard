"""Hot-path request orchestration separating response-critical work from cold-path telemetry."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from app.core.auth import TenantContext
from app.core.cache import SemanticCache
from app.core.cost_guard import (
    BudgetExceededError,
    CostGuard,
    estimate_tokens_from_text,
)
from app.core.embedder import Embedder
from app.core.providers import ProviderError, ResilientProviderExecutor
from app.core.router import SemanticRouter, normalize_conversation_context
from app.observability.metrics import MetricsRegistry
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse
from app.workers.telemetry import TelemetryJob, TelemetryWorker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GatewayResult:
    """Completed chat completion response plus safe diagnostic headers."""

    response: ChatCompletionResponse
    headers: dict[str, str]
    cache_status: str
    selected_model: str
    router_latency_ms: float
    end_to_end_latency_ms: float


class GatewayService:
    """Coordinates auth'd hot path: embed -> cache -> route -> budget -> provider -> cold path."""

    def __init__(
        self,
        router: SemanticRouter,
        embedder: Embedder,
        cache: SemanticCache,
        cost_guard: CostGuard,
        executor: ResilientProviderExecutor,
        telemetry: TelemetryWorker,
        metrics: MetricsRegistry,
        route_config_version: str,
        low_cost_model: str = "low-cost-model",
        max_output_tokens: int = 4096,
    ) -> None:
        self._router = router
        self._embedder = embedder
        self._cache = cache
        self._cost_guard = cost_guard
        self._executor = executor
        self._telemetry = telemetry
        self._metrics = metrics
        self._route_config_version = route_config_version
        self._low_cost_model = low_cost_model
        self._max_output_tokens = max_output_tokens

    async def handle_chat_completion(
        self,
        tenant: TenantContext,
        request: ChatCompletionRequest,
        request_id: str | None = None,
        cache_control_header: str | None = None,
    ) -> GatewayResult:
        req_id = request_id or f"req_{uuid.uuid4().hex[:16]}"
        e2e_start = time.perf_counter()

        if request.max_tokens is not None and request.max_tokens > self._max_output_tokens:
            request = request.model_copy(update={"max_tokens": self._max_output_tokens})

        # Step 1: Normalize context and compute prompt embedding once for cache + router.
        context_text = normalize_conversation_context(request.messages)
        probe_text = context_text
        for msg in reversed(request.messages):
            if msg.role == "user" and msg.text_content().strip():
                probe_text = msg.text_content().strip()
                break
        embedding = self._embedder.embed(probe_text)

        # Step 2: Semantic cache lookup scoped by tenant + model/route config version.
        cache_version = f"{self._route_config_version}:{request.model}"
        cache_result = await self._cache.lookup(
            tenant_id=tenant.tenant_id,
            request=request,
            model_version=cache_version,
            embedding=embedding,
            cache_control_header=cache_control_header,
        )

        if cache_result.status == "HIT" and cache_result.response is not None:
            router_ms = round((time.perf_counter() - e2e_start) * 1000.0, 3)
            usage = cache_result.response.usage
            in_tok = usage.prompt_tokens if usage else estimate_tokens_from_text(context_text)
            out_tok = usage.completion_tokens if usage else 0
            selected_model = cache_result.cached_model or cache_result.response.model

            cost = self._cost_guard.calculate_cost_breakdown(
                model=selected_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_hit=True,
                is_estimate=usage is None,
            )
            e2e_ms = round((time.perf_counter() - e2e_start) * 1000.0, 3)

            self._record_metrics(
                model=selected_model,
                cache_status="HIT",
                status_code=200,
                route_name=f"cache_{cache_result.match_type or 'exact'}",
                router_ms=router_ms,
                e2e_ms=e2e_ms,
                in_tokens=in_tok,
                out_tokens=out_tok,
                actual_cost=cost.actual_cost_usd,
                savings_usd=cost.estimated_savings_usd,
            )

            self._telemetry.enqueue(
                TelemetryJob(
                    usage_record={
                        "request_id": req_id,
                        "tenant_id": tenant.tenant_id,
                        "requested_model": request.model,
                        "selected_model": selected_model,
                        "selected_provider": "cache",
                        "route_name": f"cache_{cache_result.match_type or 'exact'}",
                        "route_reason": cache_result.reason,
                        "route_confidence": cache_result.similarity or 1.0,
                        "cache_status": "HIT",
                        "used_failover": False,
                        "attempt_count": 0,
                        "status_code": 200,
                        "error_category": None,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "usage_is_estimate": cost.is_estimate,
                        "actual_cost_usd": cost.actual_cost_usd,
                        "baseline_cost_usd": cost.baseline_cost_usd,
                        "estimated_savings_usd": cost.estimated_savings_usd,
                        "pricing_version": cost.pricing_version,
                        "router_latency_ms": router_ms,
                        "end_to_end_latency_ms": e2e_ms,
                    }
                )
            )

            return GatewayResult(
                response=cache_result.response,
                headers={
                    "X-Request-Id": req_id,
                    "X-Router-Model": selected_model,
                    "X-Cache-Status": "HIT",
                    "X-Router-Latency-Ms": f"{router_ms:.3f}",
                    "X-Estimated-Savings-USD": f"{cost.estimated_savings_usd:.6f}",
                },
                cache_status="HIT",
                selected_model=selected_model,
                router_latency_ms=router_ms,
                end_to_end_latency_ms=e2e_ms,
            )

        # Step 3: Route selection (heuristics + semantic similarity + confidence fallback).
        decision = self._router.route(
            messages=request.messages,
            requested_model=request.model,
            query_vector=embedding,
        )
        selected_model = decision.selected_model
        selected_provider = decision.selected_provider
        route_reason = decision.reason

        # Step 4: Atomic tenant budget check & upper-bound reservation.
        est_in_tokens = estimate_tokens_from_text(context_text)
        est_out_tokens = min(request.max_tokens or 512, self._max_output_tokens)
        est_reserve_usd = self._cost_guard.estimate_reservation_usd(
            model=selected_model,
            input_tokens=est_in_tokens,
            max_output_tokens=est_out_tokens,
        )
        reservation = await self._cost_guard.reserve_budget(
            tenant_id=tenant.tenant_id,
            estimated_cost_usd=est_reserve_usd,
            daily_limit_usd=tenant.daily_budget_usd,
        )

        if not reservation.allowed:
            if tenant.budget_policy == "downgrade" and selected_model != self._low_cost_model:
                downgrade_reserve = self._cost_guard.estimate_reservation_usd(
                    model=self._low_cost_model,
                    input_tokens=est_in_tokens,
                    max_output_tokens=est_out_tokens,
                )
                reservation = await self._cost_guard.reserve_budget(
                    tenant_id=tenant.tenant_id,
                    estimated_cost_usd=downgrade_reserve,
                    daily_limit_usd=tenant.daily_budget_usd,
                )
                if reservation.allowed:
                    selected_model = self._low_cost_model
                    route_reason = f"budget_downgrade_from:{decision.selected_model}"
                else:
                    self._metrics.errors_total.labels(category="budget_exceeded").inc()
                    raise BudgetExceededError(reservation)
            else:
                self._metrics.errors_total.labels(category="budget_exceeded").inc()
                raise BudgetExceededError(reservation)

        router_ms = round((time.perf_counter() - e2e_start) * 1000.0, 3)

        # Step 5: Execute upstream provider call with retries, circuit breaker, and failover.
        try:
            call_result = await self._executor.execute(
                request=request,
                primary_provider=selected_provider,
                primary_model=selected_model,
                request_id=req_id,
            )
        except ProviderError as exc:
            # Release reserved budget on failed call so failed requests don't lock budget.
            if reservation.reserved_usd > 0:
                await self._cost_guard.reconcile_budget(
                    tenant_id=tenant.tenant_id,
                    reserved_usd=reservation.reserved_usd,
                    actual_cost_usd=0.0,
                )
            e2e_ms = round((time.perf_counter() - e2e_start) * 1000.0, 3)
            self._record_metrics(
                model=selected_model,
                cache_status=cache_result.status,
                status_code=502,
                route_name=decision.route_name,
                router_ms=router_ms,
                e2e_ms=e2e_ms,
                in_tokens=est_in_tokens,
                out_tokens=0,
                actual_cost=0.0,
                savings_usd=0.0,
            )
            self._metrics.errors_total.labels(category=exc.category).inc()
            self._telemetry.enqueue(
                TelemetryJob(
                    usage_record={
                        "request_id": req_id,
                        "tenant_id": tenant.tenant_id,
                        "requested_model": request.model,
                        "selected_model": selected_model,
                        "selected_provider": exc.provider,
                        "route_name": decision.route_name,
                        "route_reason": route_reason,
                        "route_confidence": decision.confidence,
                        "cache_status": cache_result.status,
                        "used_failover": False,
                        "attempt_count": 1,
                        "status_code": exc.status_code or 502,
                        "error_category": exc.category,
                        "input_tokens": est_in_tokens,
                        "output_tokens": 0,
                        "usage_is_estimate": True,
                        "actual_cost_usd": 0.0,
                        "baseline_cost_usd": 0.0,
                        "estimated_savings_usd": 0.0,
                        "pricing_version": self._cost_guard.pricing_version,
                        "router_latency_ms": router_ms,
                        "end_to_end_latency_ms": e2e_ms,
                    }
                )
            )
            raise

        # Step 6: Reconcile actual cost against reserved budget.
        usage = call_result.response.usage
        actual_in = usage.prompt_tokens if usage else est_in_tokens
        actual_out = usage.completion_tokens if usage else 0
        cost = self._cost_guard.calculate_cost_breakdown(
            model=call_result.model,
            input_tokens=actual_in,
            output_tokens=actual_out,
            cache_hit=False,
            is_estimate=call_result.usage_is_estimate,
        )
        if reservation.reserved_usd > 0 or cost.actual_cost_usd > 0:
            await self._cost_guard.reconcile_budget(
                tenant_id=tenant.tenant_id,
                reserved_usd=reservation.reserved_usd,
                actual_cost_usd=cost.actual_cost_usd,
            )

        e2e_ms = round((time.perf_counter() - e2e_start) * 1000.0, 3)
        if call_result.used_failover:
            self._metrics.failovers_total.labels(provider=call_result.provider).inc()

        self._record_metrics(
            model=call_result.model,
            cache_status=cache_result.status,
            status_code=200,
            route_name=decision.route_name,
            router_ms=router_ms,
            e2e_ms=e2e_ms,
            in_tokens=actual_in,
            out_tokens=actual_out,
            actual_cost=cost.actual_cost_usd,
            savings_usd=cost.estimated_savings_usd,
        )

        # Step 7: Enqueue cold-path ledger write, eligible cache write, and shadow eval sample.
        cache_write = (
            (tenant.tenant_id, request, cache_version, embedding, call_result.response, cache_control_header)
            if cache_result.status == "MISS"
            else None
        )
        self._telemetry.enqueue(
            TelemetryJob(
                usage_record={
                    "request_id": req_id,
                    "tenant_id": tenant.tenant_id,
                    "requested_model": request.model,
                    "selected_model": call_result.model,
                    "selected_provider": call_result.provider,
                    "route_name": decision.route_name,
                    "route_reason": route_reason,
                    "route_confidence": decision.confidence,
                    "cache_status": cache_result.status,
                    "used_failover": call_result.used_failover,
                    "attempt_count": len(call_result.attempts),
                    "status_code": 200,
                    "error_category": None,
                    "input_tokens": actual_in,
                    "output_tokens": actual_out,
                    "usage_is_estimate": cost.is_estimate,
                    "actual_cost_usd": cost.actual_cost_usd,
                    "baseline_cost_usd": cost.baseline_cost_usd,
                    "estimated_savings_usd": cost.estimated_savings_usd,
                    "pricing_version": cost.pricing_version,
                    "router_latency_ms": router_ms,
                    "end_to_end_latency_ms": e2e_ms,
                },
                cache_write=cache_write,
                shadow_eval_eligible=True,
                baseline_model=self._cost_guard.baseline_model,
            )
        )

        logger.info(
            "Handled request",
            extra={
                "request_id": req_id,
                "tenant_id": tenant.tenant_id,
                "model": call_result.model,
                "cache_status": cache_result.status,
                "route_name": decision.route_name,
                "status_code": 200,
            },
        )

        return GatewayResult(
            response=call_result.response,
            headers={
                "X-Request-Id": req_id,
                "X-Router-Model": call_result.model,
                "X-Cache-Status": cache_result.status,
                "X-Router-Latency-Ms": f"{router_ms:.3f}",
                "X-Estimated-Savings-USD": f"{cost.estimated_savings_usd:.6f}",
            },
            cache_status=cache_result.status,
            selected_model=call_result.model,
            router_latency_ms=router_ms,
            end_to_end_latency_ms=e2e_ms,
        )

    def _record_metrics(
        self,
        model: str,
        cache_status: str,
        status_code: int,
        route_name: str,
        router_ms: float,
        e2e_ms: float,
        in_tokens: int,
        out_tokens: int,
        actual_cost: float,
        savings_usd: float,
    ) -> None:
        self._metrics.requests_total.labels(
            model=model,
            cache_status=cache_status,
            status_code=str(status_code),
            route_name=route_name,
        ).inc()
        self._metrics.router_latency_seconds.observe(router_ms / 1000.0)
        self._metrics.end_to_end_latency_seconds.labels(cache_status=cache_status).observe(
            e2e_ms / 1000.0
        )
        self._metrics.tokens_total.labels(model=model, direction="input").inc(in_tokens)
        self._metrics.tokens_total.labels(model=model, direction="output").inc(out_tokens)
        if actual_cost > 0:
            self._metrics.cost_usd_total.labels(
                model=model, pricing_version=self._cost_guard.pricing_version
            ).inc(actual_cost)
        if savings_usd > 0:
            self._metrics.savings_usd_total.labels(
                pricing_version=self._cost_guard.pricing_version
            ).inc(savings_usd)

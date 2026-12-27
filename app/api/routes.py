"""HTTP endpoint handlers for RouteGuard."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import require_admin, require_tenant
from app.core.auth import TenantContext
from app.core.cost_guard import BudgetExceededError, BudgetStoreUnavailableError
from app.core.providers import ProviderError
from app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    DependencyStatus,
    HealthResponse,
    ModelCard,
    ModelListResponse,
    ReadyResponse,
    UsageSummaryResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    """Process liveness check."""
    return HealthResponse(status="ok", version=request.app.state.settings.app_version)


@router.get("/ready", response_model=ReadyResponse, tags=["ops"])
async def ready(request: Request) -> ReadyResponse:
    """Readiness check for Redis, database, and embedding backend."""
    deps: dict[str, DependencyStatus] = {}
    db_ok = await request.app.state.db.ping()
    deps["database"] = DependencyStatus(
        status="ok" if db_ok else "error",
        detail="reachable" if db_ok else "unreachable",
    )

    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is None:
        deps["redis"] = DependencyStatus(status="degraded", detail="in-memory fallback active")
    else:
        try:
            await redis_client.ping()
            deps["redis"] = DependencyStatus(status="ok", detail="reachable")
        except Exception as exc:
            deps["redis"] = DependencyStatus(status="degraded", detail=f"unreachable: {exc.__class__.__name__}")

    embedder = request.app.state.embedder
    deps["embedder"] = DependencyStatus(
        status="ok" if embedder.backend_name == "fastembed" else "degraded",
        detail=f"{embedder.backend_name}:{embedder.model_name}",
    )

    overall = "ready" if db_ok and deps["redis"].status == "ok" else ("degraded" if db_ok else "not_ready")
    return ReadyResponse(status=overall, dependencies=deps)


@router.get("/v1/models", response_model=ModelListResponse, tags=["openai"])
async def list_models(
    request: Request,
    _tenant: TenantContext = Depends(require_tenant),
) -> ModelListResponse:
    """List `auto` plus configured routes and models exposed by the gateway."""
    routes_cfg = request.app.state.routes_config
    cards = [ModelCard(id="auto", owned_by="routeguard", route="dynamic")]
    seen: set[str] = {"auto"}
    for route in routes_cfg.routes:
        if route.target_model not in seen:
            seen.add(route.target_model)
            cards.append(ModelCard(id=route.target_model, owned_by=route.provider, route=route.name))
    if routes_cfg.default_fallback_model not in seen:
        cards.append(ModelCard(id=routes_cfg.default_fallback_model, owned_by="routeguard", route="fallback"))
    return ModelListResponse(data=cards)


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["openai"])
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    tenant: TenantContext = Depends(require_tenant),
    x_request_id: str | None = Header(default=None),
    cache_control: str | None = Header(default=None),
) -> Response:
    """OpenAI-compatible chat completion endpoint supporting `model='auto'`."""
    semaphore = request.app.state.concurrency_semaphore
    req_id = x_request_id or f"req_{uuid.uuid4().hex[:16]}"

    async with semaphore:
        try:
            result = await request.app.state.gateway.handle_chat_completion(
                tenant=tenant,
                request=payload,
                request_id=req_id,
                cache_control_header=cache_control,
            )
        except BudgetExceededError as exc:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": {
                        "message": "Tenant daily budget exceeded",
                        "type": "budget_exceeded",
                        "limit_usd": exc.reservation.limit_usd,
                        "remaining_usd": exc.reservation.remaining_usd,
                    }
                },
                headers={"X-Request-Id": req_id},
            )
        except BudgetStoreUnavailableError as exc:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"error": {"message": str(exc), "type": "budget_store_unavailable"}},
                headers={"X-Request-Id": req_id},
            )
        except ProviderError as exc:
            http_status = status.HTTP_504_GATEWAY_TIMEOUT if exc.category == "timeout" else status.HTTP_502_BAD_GATEWAY
            raise HTTPException(
                status_code=http_status,
                detail={"message": str(exc), "category": exc.category, "provider": exc.provider},
                headers={"X-Request-Id": req_id},
            ) from exc

    if payload.stream:
        # Minimal SSE compatibility wrapper emitting the normalized response as a single delta + [DONE].
        content_text = result.response.choices[0].message.content if result.response.choices else ""

        async def _sse_stream():
            chunk = {
                "id": result.response.id,
                "object": "chat.completion.chunk",
                "created": result.response.created,
                "model": result.response.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": content_text},
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers=result.headers,
        )

    for header_name, header_val in result.headers.items():
        response.headers[header_name] = header_val
    return JSONResponse(content=result.response.model_dump(mode="json"), headers=result.headers)


@router.get("/admin/usage", response_model=UsageSummaryResponse, tags=["admin"])
async def admin_usage(
    request: Request,
    tenant_id: str | None = Query(default=None, description="Optional tenant filter"),
    _: None = Depends(require_admin),
) -> UsageSummaryResponse:
    """Authenticated admin/tenant usage summary backed by the durable ledger."""
    summary = await request.app.state.db.get_usage_summary(tenant_id=tenant_id)
    budget_remaining: float | None = None
    if tenant_id is not None:
        spent = await request.app.state.cost_guard.get_spent_usd(tenant_id)
        # Look up tenant budget if configured in the bootstrap key store.
        limit = 10.0
        for ctx in request.app.state.api_key_store._by_hash.values():
            if ctx.tenant_id == tenant_id:
                limit = ctx.daily_budget_usd
                break
        budget_remaining = round(max(0.0, limit - spent), 6)

    summary["budget_remaining_usd"] = budget_remaining
    return UsageSummaryResponse(**summary)


@router.get("/metrics", tags=["ops"])
async def prometheus_metrics(request: Request) -> Response:
    """Expose Prometheus scrape endpoint."""
    payload, content_type = request.app.state.metrics.render()
    return Response(content=payload, media_type=content_type)

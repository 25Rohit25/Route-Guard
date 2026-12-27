"""FastAPI application factory and lifespan wiring for RouteGuard."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.auth import ApiKeyStore
from app.core.cache import SemanticCache
from app.core.config import Settings, load_pricing_config, load_routes_config
from app.core.cost_guard import CostGuard
from app.core.embedder import Embedder, build_embedder
from app.core.providers import (
    MockProviderAdapter,
    OpenAICompatibleAdapter,
    ProviderAdapter,
    ResilientProviderExecutor,
)
from app.core.router import SemanticRouter
from app.db.session import Database
from app.observability.logging import configure_logging
from app.observability.metrics import MetricsRegistry
from app.services.gateway import GatewayService
from app.workers.telemetry import TelemetryWorker

logger = logging.getLogger(__name__)


async def _connect_redis(redis_url: str) -> Any | None:
    if not redis_url:
        return None
    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(redis_url, decode_responses=False, socket_connect_timeout=1.5)
        await client.ping()
        logger.info("Connected to Redis")
        return client
    except Exception as exc:
        logger.warning(
            "Redis unavailable (%s); continuing with in-memory fallback for local dev",
            exc.__class__.__name__,
        )
        return None


def _build_providers(settings: Settings) -> tuple[dict[str, ProviderAdapter], str | None]:
    if settings.provider_mode.strip().lower() == "mock":
        return (
            {
                "primary": MockProviderAdapter(name="mock-primary"),
                "failover": MockProviderAdapter(name="mock-failover"),
            },
            "failover",
        )

    providers: dict[str, ProviderAdapter] = {
        "primary": OpenAICompatibleAdapter(
            name="primary",
            base_url=settings.provider_base_url,
            api_key=settings.provider_api_key,
            timeout_connect_s=settings.provider_timeout_connect_s,
            timeout_read_s=settings.provider_timeout_read_s,
            timeout_write_s=settings.provider_timeout_write_s,
        )
    }
    failover_name: str | None = None
    if settings.failover_provider_base_url and settings.failover_provider_api_key:
        providers["failover"] = OpenAICompatibleAdapter(
            name="failover",
            base_url=settings.failover_provider_base_url,
            api_key=settings.failover_provider_api_key,
            timeout_connect_s=settings.provider_timeout_connect_s,
            timeout_read_s=settings.provider_timeout_read_s,
            timeout_write_s=settings.provider_timeout_write_s,
        )
        failover_name = "failover"
    else:
        failover_name = "primary"
    return providers, failover_name


def create_app(
    settings: Settings | None = None,
    *,
    embedder_override: Embedder | None = None,
    providers_override: dict[str, ProviderAdapter] | None = None,
    failover_provider_override: str | None = None,
    redis_client_override: Any | None = None,
    skip_redis_connect: bool = False,
) -> FastAPI:
    """Create and configure a RouteGuard FastAPI instance."""
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    routes_cfg = load_routes_config(cfg.routes_config_path)
    pricing_cfg = load_pricing_config(cfg.pricing_config_path)
    metrics = MetricsRegistry()
    db = Database(cfg.database_url)
    api_key_store = ApiKeyStore(pepper=cfg.api_key_pepper)
    for tenant_id, raw_key in cfg.parse_bootstrap_keys():
        api_key_store.register_raw_key(tenant_id=tenant_id, raw_key=raw_key)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init_schema(pricing=pricing_cfg)
        redis_client = redis_client_override
        if redis_client is None and not skip_redis_connect:
            redis_client = await _connect_redis(cfg.redis_url)

        embedder = embedder_override or build_embedder(
            backend=cfg.embedding_backend,
            model_name=cfg.embedding_model_name,
            dimension=cfg.embedding_dim,
        )
        semantic_router = SemanticRouter(routes_cfg, embedder)
        cache = SemanticCache(
            redis_client=redis_client,
            key_prefix=cfg.redis_key_prefix,
            default_ttl_seconds=cfg.cache_default_ttl_seconds,
            similarity_threshold=cfg.cache_similarity_threshold,
            max_temperature=cfg.cache_max_temperature,
            fail_open=cfg.cache_fail_open,
            enabled=cfg.cache_enabled,
        )
        cost_guard = CostGuard(
            pricing=pricing_cfg,
            baseline_model=routes_cfg.baseline_model or cfg.baseline_model,
            redis_client=redis_client,
            key_prefix=cfg.redis_key_prefix,
            fail_closed=cfg.budget_fail_closed,
        )
        if providers_override is not None:
            providers = providers_override
            failover_name = failover_provider_override
        else:
            providers, failover_name = _build_providers(cfg)

        executor = ResilientProviderExecutor(
            providers=providers,
            default_fallback_model=routes_cfg.default_fallback_model or cfg.default_fallback_model,
            failover_provider_name=failover_name,
            max_retries=cfg.provider_max_retries,
            backoff_base_s=cfg.provider_backoff_base_s,
            backoff_max_s=cfg.provider_backoff_max_s,
            circuit_failure_threshold=cfg.circuit_breaker_failure_threshold,
            circuit_recovery_s=cfg.circuit_breaker_recovery_s,
        )
        telemetry = TelemetryWorker(
            db=db,
            cache=cache,
            metrics=metrics,
            queue_maxsize=cfg.telemetry_queue_maxsize,
            shadow_eval_sample_rate=cfg.shadow_eval_sample_rate,
        )
        telemetry.start()

        low_cost_model = next(
            (r.target_model for r in routes_cfg.routes if r.name == "simple_utility"),
            routes_cfg.default_fallback_model,
        )
        app.state.settings = cfg
        app.state.routes_config = routes_cfg
        app.state.pricing_config = pricing_cfg
        app.state.metrics = metrics
        app.state.db = db
        app.state.redis_client = redis_client
        app.state.embedder = embedder
        app.state.api_key_store = api_key_store
        app.state.cost_guard = cost_guard
        app.state.cache = cache
        app.state.telemetry = telemetry
        app.state.concurrency_semaphore = asyncio.Semaphore(cfg.max_concurrent_requests)
        app.state.gateway = GatewayService(
            router=semantic_router,
            embedder=embedder,
            cache=cache,
            cost_guard=cost_guard,
            executor=executor,
            telemetry=telemetry,
            metrics=metrics,
            route_config_version=routes_cfg.version,
            low_cost_model=low_cost_model,
            max_output_tokens=cfg.max_output_tokens,
        )

        try:
            yield
        finally:
            await telemetry.stop()
            if redis_client is not None and redis_client_override is None:
                await redis_client.aclose()
            await db.close()

    app = FastAPI(
        title="RouteGuard",
        description="Semantic LLM Router & Cost-Guard Proxy (OpenAI-compatible gateway)",
        version=cfg.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Admin-Key", "X-Request-Id", "Cache-Control"],
        expose_headers=[
            "X-Request-Id",
            "X-Router-Model",
            "X-Cache-Status",
            "X-Router-Latency-Ms",
            "X-Estimated-Savings-USD",
        ],
    )

    @app.middleware("http")
    async def enforce_request_size_limit(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > cfg.max_request_body_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"error": {"message": "Request body exceeds maximum allowed size"}},
                    )
            except ValueError:
                pass
        return await call_next(request)

    app.include_router(api_router)
    return app


app = create_app()

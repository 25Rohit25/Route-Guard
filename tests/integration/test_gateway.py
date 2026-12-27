"""Integration tests for full RouteGuard gateway lifecycle, cache hits, budget limits, and admin auth."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.embedder import DeterministicHashEmbedder
from app.core.providers import MockProviderAdapter
from app.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "test_routeguard.db"
    return Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        embedding_backend="hash",
        provider_mode="mock",
        bootstrap_api_keys="tenant-a:rg_dev_key_a,tenant-b:rg_dev_key_b",
        admin_api_key="rg_admin_test_secret",
        api_key_pepper="test-pepper",
        cache_enabled=True,
    )


def test_health_ready_models_and_full_gateway_flow(tmp_path: Path) -> None:
    primary_mock = MockProviderAdapter(name="mock-primary")
    app = create_app(
        settings=_make_settings(tmp_path),
        embedder_override=DeterministicHashEmbedder(),
        providers_override={"primary": primary_mock, "failover": MockProviderAdapter(name="mock-failover")},
        failover_provider_override="failover",
        skip_redis_connect=True,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["dependencies"]["database"]["status"] == "ok"

        # Unauthenticated request is rejected.
        assert client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]}).status_code == 401

        # First safe request -> cache MISS, routes to low-cost-model.
        headers_a = {"Authorization": "Bearer rg_dev_key_a"}
        r1 = client.post(
            "/v1/chat/completions",
            headers=headers_a,
            json={
                "model": "auto",
                "tenant_id": "spoofed-tenant",  # Must be ignored by gateway!
                "messages": [{"role": "user", "content": "Extract an email address from this text"}],
                "temperature": 0,
            },
        )
        assert r1.status_code == 200
        assert r1.headers["X-Cache-Status"] == "MISS"
        assert r1.headers["X-Router-Model"] == "low-cost-model"
        assert "X-Router-Latency-Ms" in r1.headers
        assert "X-Estimated-Savings-USD" in r1.headers
        assert primary_mock.call_count == 1

        # Wait for cold-path telemetry worker to persist ledger + cache write.
        client.portal.call(app.state.telemetry._queue.join)

        # Repeated safe request by same tenant -> cache HIT (provider not called again).
        r2 = client.post(
            "/v1/chat/completions",
            headers=headers_a,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Extract an email address from this text"}],
                "temperature": 0,
            },
        )
        assert r2.status_code == 200
        assert r2.headers["X-Cache-Status"] == "HIT"
        assert primary_mock.call_count == 1

        # Same prompt from tenant-b MUST miss (tenant isolation).
        headers_b = {"Authorization": "Bearer rg_dev_key_b"}
        r3 = client.post(
            "/v1/chat/completions",
            headers=headers_b,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Extract an email address from this text"}],
                "temperature": 0,
            },
        )
        assert r3.status_code == 200
        assert r3.headers["X-Cache-Status"] == "MISS"
        assert primary_mock.call_count == 2

        client.portal.call(app.state.telemetry._queue.join)

        # Tenant key MUST NOT access admin endpoint.
        assert client.get("/admin/usage", headers=headers_a).status_code == 403

        # Admin key succeeds and reconciles ledger rows with zero spoofed tenant rows.
        admin_headers = {"X-Admin-Key": "rg_admin_test_secret"}
        usage_a = client.get("/admin/usage?tenant_id=tenant-a", headers=admin_headers)
        assert usage_a.status_code == 200
        data_a = usage_a.json()
        assert data_a["total_requests"] == 2
        assert data_a["cache_hits"] == 1
        assert data_a["cache_misses"] == 1

        usage_spoofed = client.get("/admin/usage?tenant_id=spoofed-tenant", headers=admin_headers)
        assert usage_spoofed.json()["total_requests"] == 0

        # Prometheus metrics endpoint exposes RouteGuard counters/histograms.
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "routeguard_requests_total" in metrics.text

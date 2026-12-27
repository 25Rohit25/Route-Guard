-- RouteGuard initial PostgreSQL schema (Milestone 5)
-- Enforce tenant scoping on every read/write query in application code.

CREATE TABLE IF NOT EXISTS tenants (
    id VARCHAR(128) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    daily_budget_usd DOUBLE PRECISION NOT NULL DEFAULT 10.0,
    budget_policy VARCHAR(32) NOT NULL DEFAULT 'reject',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_keys (
    id VARCHAR(128) PRIMARY KEY,
    tenant_id VARCHAR(128) NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    key_hash VARCHAR(128) NOT NULL UNIQUE,
    label VARCHAR(255) NOT NULL DEFAULT 'default',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_api_keys_tenant_id ON api_keys(tenant_id);

CREATE TABLE IF NOT EXISTS pricing_versions (
    version VARCHAR(64) PRIMARY KEY,
    currency VARCHAR(16) NOT NULL DEFAULT 'USD',
    is_placeholder BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT NOT NULL DEFAULT '',
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS usage_records (
    id BIGSERIAL PRIMARY KEY,
    request_id VARCHAR(128) NOT NULL UNIQUE,
    tenant_id VARCHAR(128) NOT NULL,
    requested_model VARCHAR(128) NOT NULL,
    selected_model VARCHAR(128) NOT NULL,
    selected_provider VARCHAR(64) NOT NULL,
    route_name VARCHAR(64) NOT NULL,
    route_reason TEXT NOT NULL,
    route_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cache_status VARCHAR(16) NOT NULL,
    used_failover BOOLEAN NOT NULL DEFAULT FALSE,
    attempt_count INTEGER NOT NULL DEFAULT 1,
    status_code INTEGER NOT NULL DEFAULT 200,
    error_category VARCHAR(64),
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    usage_is_estimate BOOLEAN NOT NULL DEFAULT FALSE,
    actual_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    baseline_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    estimated_savings_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pricing_version VARCHAR(64) NOT NULL,
    router_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    end_to_end_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_usage_tenant_created ON usage_records(tenant_id, created_at);
CREATE INDEX IF NOT EXISTS ix_usage_model_created ON usage_records(selected_model, created_at);

CREATE TABLE IF NOT EXISTS evaluation_records (
    id BIGSERIAL PRIMARY KEY,
    request_id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(128) NOT NULL,
    dataset_version VARCHAR(64) NOT NULL DEFAULT 'shadow',
    category VARCHAR(64) NOT NULL DEFAULT 'unknown',
    routed_model VARCHAR(128) NOT NULL,
    baseline_model VARCHAR(128) NOT NULL,
    score DOUBLE PRECISION,
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_eval_tenant_id ON evaluation_records(tenant_id);

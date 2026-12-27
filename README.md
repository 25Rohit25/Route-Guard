# RouteGuard — Semantic LLM Router & Cost-Guard Proxy

An OpenAI-compatible AI gateway that caches safe repeated requests per tenant, routes prompts across economy and frontier models with confidence fallback, enforces atomic tenant budgets, handles provider failover, and records durable cost and latency telemetry.

---

## 1. Benchmark & Verification Summary (Offline Harness)

> **Honesty notice:** No live LLM provider benchmarks have been run yet. The table below reports **actual offline pipeline verification results** executed on `evals/dataset.jsonl` (18 prompts, `PROVIDER_MODE=mock`, `EMBEDDING_BACKEND=hash`, placeholder pricing version `placeholder-2026-01`, Windows 11 / Python 3.12.6). Do **not** cite these numbers as real-world LLM cost savings or answer-quality outcomes—re-run with live provider models and `fastembed` (`BAAI/bge-small-en-v1.5`) before making any savings or quality claim.

| Strategy | Cache | Cost (USD, placeholder) | Savings % vs baseline | Cache Hit % (eligible) | Unsafe Cache Hits | Router Overhead p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | Off | `$0.007270` | `0.00%` | n/a | `0` | `0.000` |
| `rule_router` | Off | `$0.003351` | `53.91%` | n/a | `0` | `1.588` |
| `routeguard` | Off | `$0.005008` | `31.11%` | n/a | `0` | `1.459` |
| `routeguard` | On | `$0.004558` | `37.30%` | `12.50%` | `0` | `1.712` |

**What this shows honestly:**
- `rule_router` routed more prompts to `low-cost-model` than `routeguard` under the offline `hash` embedder because `routeguard`'s semantic router enforces a conservative confidence threshold (`0.78`) and margin (`0.05`), safely falling back to `strong-model` on lower-similarity inputs.
- Both personalized (`My invoice...`) and time-sensitive (`...right now?`) prompts bypassed the cache (`0` unsafe cache hits).
- Exact duplicate safe prompts (`eval-008`, `eval-018`) hit the cache (`2 / 16` eligible = `12.50%`).
- `pytest` verification: **20 passed** across unit, integration, and OpenAI contract tests.

---

## 2. Quickstart

### Option A: Docker Compose (API + Redis Stack + PostgreSQL + Prometheus + Grafana)

```bash
cp .env.example .env
# Edit .env with real provider settings or keep PROVIDER_MODE=mock for offline testing
docker compose up --build
```

Services:
- Gateway API: `http://localhost:8000` (`/health`, `/ready`, `/v1/chat/completions`, `/v1/models`, `/admin/usage`, `/metrics`)
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (default dev login: `admin` / `change-me` — change before deploying)

### Option B: Local Python (offline mock mode, no Redis/Postgres required)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Optional neural embeddings (downloads BAAI/bge-small-en-v1.5 ONNX model):
# pip install -e ".[embeddings]"

PROVIDER_MODE=mock EMBEDDING_BACKEND=hash uvicorn app.main:app --reload
```

### Example OpenAI-compatible request

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer rg_dev_demo_key_change_me" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Extract the meeting date as JSON: Jan 5"}],
    "temperature": 0,
    "stream": false
  }' -i
```

Diagnostic response headers returned (never includes secrets or raw prompts):
- `X-Request-Id` — correlation ID
- `X-Router-Model` — actual model selected/used
- `X-Cache-Status` — `HIT`, `MISS`, or `BYPASS`
- `X-Router-Latency-Ms` — gateway decision/cache overhead excluding upstream model response time
- `X-Estimated-Savings-USD` — estimated savings vs documented `baseline_model`

### Optional React Dashboard

```bash
cd dashboard
npm install
npm run dev
```

Open `http://localhost:5173`, enter the Gateway URL (`http://localhost:8000`) and your `ADMIN_API_KEY` (`rg_admin_dev_key_change_me` in dev) to view traffic, cache hit rate, model distribution, spend, savings, and average overhead.

---

## 3. Architecture: Hot Path and Cold Path

```text
Hot Path (synchronous — required to answer the user)
  Client POST /v1/chat/completions
    -> Bearer API key hash lookup -> TenantContext (never trusts body tenant_id)
    -> Normalize multi-turn context + embed prompt
    -> Tenant-isolated semantic cache lookup (exact first, then vector match)
         |-- HIT  -> return cached OpenAI-compatible response
         |-- MISS / BYPASS
    -> Router (heuristics + semantic cosine similarity + confidence fallback)
    -> Atomic budget reservation (Redis Lua script / in-memory lock fallback)
    -> Provider adapter (timeouts, bounded retries, jittered backoff, circuit breaker, failover)
    -> Return normalized response + diagnostic headers

Cold Path (asynchronous bounded queue — never blocks user response)
  TelemetryWorker
    -> Usage & cost ledger write -> PostgreSQL (or SQLite in local dev)
    -> Eligible response cache write -> Redis
    -> Sampled shadow evaluation record insertion (when SHADOW_EVAL_SAMPLE_RATE > 0)
```

---

## 4. Routing & Cache Policy

- **Configuration files** (outside core code, versioned):
  - [`config/routes.yaml`](config/routes.yaml) — route definitions, example utterances, heuristics, `router_confidence_threshold` (`0.78`), `router_confidence_margin` (`0.05`), `cache_similarity_threshold` (`0.95`), `default_fallback_model`.
  - [`config/pricing.yaml`](config/pricing.yaml) — versioned USD per 1M token rates (`pricing_version` stored on every ledger row).
- **Routing order:**
  1. Explicit requested model (`model != "auto"`) is honored directly.
  2. Safety heuristics (code blocks, long context, multi-turn depth, complex keywords) route directly to `complex_reasoning`.
  3. Semantic similarity compares the prompt embedding against precomputed route-example vectors.
  4. Low confidence or small margin between the top two routes falls back safely to `default_fallback_model`.
- **Cache safety rules:**
  - Every cache key is namespaced by `tenant_id` and `route_config_version:model`.
  - Multi-turn conversations use exact normalized conversation signature matching (no blind last-message reuse).
  - Bypasses cache for: streaming requests, tool/function calls, `temperature > 0.2`, `Cache-Control: no-store` / `no-cache`, `user`-scoped requests, `metadata.cache=false`, and personalized/private/time-sensitive patterns (`my account`, `my invoice`, `today`, `right now`, `ssn`, etc.).
  - When Redis is unreachable and `CACHE_FAIL_OPEN=true`, lookups degrade cleanly to `BYPASS`.

---

## 5. Cost Model & Budget Behavior

```text
estimated_cost = (input_tokens / 1_000_000) * input_price_per_million
               + (output_tokens / 1_000_000) * output_price_per_million
estimated_savings = baseline_cost - actual_cost
savings_percent = 100 * estimated_savings / baseline_cost   (None when baseline_cost == 0)
```

- Pre-call **atomic reservation** in integer microdollars via Redis Lua script prevents concurrent requests from overspending a tenant's daily limit.
- Post-call **reconciliation** adjusts the reserved upper bound to actual provider token usage (or releases the reservation to `$0` if the upstream call failed).
- Configurable budget behavior on exhaustion: `reject` (HTTP `429`) or `downgrade` (attempt economy model).
- Configurable degradation when Redis budget store is unreachable: `BUDGET_FAIL_CLOSED=true` returns HTTP `503`; `false` continues in degraded mode.

---

## 6. Evaluation Methodology & Reproducibility

Reproduce the offline verification table:

```bash
python -m evals.run_baseline --output evals/results/baseline.json
python -m evals.run_routeguard --strategy rule_router --no-cache --output evals/results/rule_router.json
python -m evals.run_routeguard --strategy routeguard --no-cache --output evals/results/routeguard_nocache.json
python -m evals.run_routeguard --strategy routeguard --output evals/results/routeguard_cache.json
python -m evals.compare \
  --baseline evals/results/baseline.json \
  --runs evals/results/rule_router.json evals/results/routeguard_nocache.json evals/results/routeguard_cache.json
```

Run live evaluation against an OpenAI-compatible provider (uses your own API credits):

```bash
python -m evals.run_baseline --mode live --base-url https://api.openai.com/v1 --api-key "$OPENAI_API_KEY"
python -m evals.run_routeguard --mode live --embedder fastembed --base-url https://api.openai.com/v1 --api-key "$OPENAI_API_KEY"
```

Load testing with [k6](https://k6.io/):

```bash
BASE_URL=http://localhost:8000 API_KEY=rg_dev_demo_key_change_me k6 run loadtest/k6_router_test.js
```

---

## 7. Security, Limitations & Trade-offs

- **Security:**
  - API keys are hashed via HMAC-SHA256 with `API_KEY_PEPPER` and verified in constant time; raw keys are never stored or logged.
  - Admin endpoint (`/admin/usage`) requires a separate `ADMIN_API_KEY` (`X-Admin-Key` or Bearer).
  - Body-supplied `tenant_id` values are strictly ignored.
  - Request body size, output token cap, and concurrency semaphore limits are enforced.
  - Structured JSON logs redact bearer/API key substrings.
- **Known limitations:**
  - `config/pricing.yaml` and `config/routes.yaml` contain **placeholder** rates and model IDs (`low-cost-model`, `strong-model`). Verify against your provider's live documentation before deploying.
  - The default `hash` embedder is a lightweight offline fallback for CI/testing—use `EMBEDDING_BACKEND=fastembed` (`BAAI/bge-small-en-v1.5`) for real semantic matching.
  - The Redis semantic cache scans up to `max_semantic_scan` recent keys per tenant namespace; switch to a RediSearch vector index (FT.CREATE / KNN) when scaling to large cache cardinalities.
  - In-process `asyncio.Queue` telemetry can lose queued items on abrupt process crash; move to a durable queue (Redis Streams / Kafka) or transactional outbox for strict accounting durability.
  - Streaming mode (`stream: true`) wraps the normalized completion as a single SSE chunk + `[DONE]` rather than proxying token-by-token upstream deltas.

---

## 8. Repository Structure

```text
app/
  main.py                  # FastAPI factory, middleware, lifespan wiring
  api/                     # routes.py, deps.py (auth & separate admin auth)
  schemas/                 # Pydantic OpenAI-compatible request/response schemas
  core/
    config.py              # Settings + YAML loaders (routes & versioned pricing)
    auth.py                # HMAC-SHA256 API key hashing & tenant lookup
    embedder.py            # FastEmbed wrapper + deterministic offline hash fallback
    cache.py               # Tenant-isolated exact + semantic cache with safety rules
    router.py              # RuleRouter v1 + SemanticRouter with heuristics/fallback
    cost_guard.py          # Pricing math + atomic Redis Lua budget reservation
    providers.py           # OpenAI-compatible & mock adapters, retries, breaker, failover
  db/                      # SQLAlchemy models, async session, migrations/001_initial.sql
  services/gateway.py      # Hot-path orchestration
  workers/telemetry.py     # Bounded cold-path worker queue
  observability/           # Prometheus metrics + secret-redacting JSON logs
config/                    # routes.yaml, pricing.yaml
evals/                     # dataset.jsonl, run_baseline.py, run_routeguard.py, compare.py
tests/                     # unit/, integration/, contract/
loadtest/                  # k6_router_test.js
monitoring/                # Prometheus config + Grafana dashboard provisioning
dashboard/                 # Optional React + Vite observability UI
Dockerfile
docker-compose.yml
pyproject.toml
.env.example
```

---

## 9. Roadmap & Tests

Run the full test suite:

```bash
python -m pytest -v
```

Planned next hardening steps:
1. Replace Redis list scan with native RediSearch HNSW vector indexing for large-scale semantic caches.
2. Add native token-by-token upstream SSE streaming passthrough with incremental usage capture.
3. Replace in-process telemetry queue with Redis Streams / transactional outbox worker process.
4. Benchmark with live providers + `fastembed` and publish category-level LLM-as-a-Judge + human review results.
5. Add CI workflow (GitHub Actions) running `pytest`, `ruff`, and container build checks on every PR.

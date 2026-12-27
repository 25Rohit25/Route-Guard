import React, { useState } from "react";

export default function App() {
  const [baseUrl, setBaseUrl] = useState("http://localhost:8000");
  const [adminKey, setAdminKey] = useState("");
  const [tenantId, setTenantId] = useState("");
  const [usage, setUsage] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function loadUsage(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      const qs = tenantId.trim() ? `?tenant_id=${encodeURIComponent(tenantId.trim())}` : "";
      const res = await fetch(`${baseUrl.replace(/\/$/, "")}/admin/usage${qs}`, {
        headers: {
          "X-Admin-Key": adminKey,
        },
      });
      if (!res.ok) {
        const body = await res.text();
        throw new Error(`HTTP ${res.status}: ${body}`);
      }
      setUsage(await res.json());
    } catch (err) {
      setUsage(null);
      setError(err instanceof Error ? err.message : "Failed to fetch usage summary");
    } finally {
      setLoading(false);
    }
  }

  const eligible = usage ? usage.cache_hits + usage.cache_misses : 0;
  const hitRate = eligible > 0 ? ((usage.cache_hits / eligible) * 100).toFixed(1) : "n/a";
  const modelEntries = usage ? Object.entries(usage.model_distribution || {}) : [];
  const maxModelCount = Math.max(1, ...modelEntries.map(([, count]) => count));

  return (
    <main className="page">
      <header className="header">
        <div>
          <h1>RouteGuard Observability</h1>
          <p className="subtitle">
            Live usage, routing distribution, cache efficiency, and cost estimates from /admin/usage
          </p>
        </div>
      </header>

      <form className="controls" onSubmit={loadUsage}>
        <label>
          Gateway URL
          <input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} required />
        </label>
        <label>
          Admin API Key (never stored)
          <input
            type="password"
            value={adminKey}
            onChange={(e) => setAdminKey(e.target.value)}
            placeholder="rg_admin_..."
            required
          />
        </label>
        <label>
          Tenant ID (optional)
          <input
            value={tenantId}
            onChange={(e) => setTenantId(e.target.value)}
            placeholder="All tenants"
          />
        </label>
        <button type="submit" disabled={loading}>
          {loading ? "Loading..." : "Refresh Usage"}
        </button>
      </form>

      {error && <div className="error">{error}</div>}

      {usage && (
        <>
          <section className="grid">
            <div className="card">
              <div className="label">Total Requests</div>
              <div className="value">{usage.total_requests}</div>
            </div>
            <div className="card">
              <div className="label">Cache Hit Rate</div>
              <div className="value">{hitRate === "n/a" ? "n/a" : `${hitRate}%`}</div>
            </div>
            <div className="card">
              <div className="label">Actual Spend (USD)</div>
              <div className="value">${usage.total_cost_usd.toFixed(6)}</div>
            </div>
            <div className="card">
              <div className="label">Estimated Savings</div>
              <div className="value">
                {usage.savings_percent === null
                  ? "n/a"
                  : `${usage.savings_percent.toFixed(1)}%`}
              </div>
            </div>
            <div className="card">
              <div className="label">Avg Router Overhead</div>
              <div className="value">{usage.avg_router_latency_ms.toFixed(2)} ms</div>
            </div>
            <div className="card">
              <div className="label">Errors</div>
              <div className="value">{usage.error_count}</div>
            </div>
          </section>

          <section className="card">
            <div className="label" style={{ marginBottom: 14 }}>
              Model Distribution
            </div>
            {modelEntries.length === 0 ? (
              <p className="subtitle">No requests recorded yet.</p>
            ) : (
              modelEntries.map(([model, count]) => (
                <div key={model} className="bar-row">
                  <span>{model}</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${(count / maxModelCount) * 100}%` }}
                    />
                  </div>
                  <span style={{ textAlign: "right" }}>{count}</span>
                </div>
              ))
            )}
            <p className="note">
              Pricing version(s): {(usage.pricing_versions || []).join(", ") || "none"}.
              Baseline costs reflect placeholder rates until updated in config/pricing.yaml.
            </p>
          </section>
        </>
      )}
    </main>
  );
}

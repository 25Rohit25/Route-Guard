"""Compare baseline vs rule router vs RouteGuard with honest metrics and raw counts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((p / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 3)


def summarize_run(payload: dict[str, Any], baseline_cost_usd: float) -> dict[str, Any]:
    records = payload.get("records", [])
    total = len(records)
    errors = sum(1 for r in records if r.get("error"))
    hits = sum(1 for r in records if r.get("cache_status") == "HIT")
    bypasses = sum(1 for r in records if r.get("cache_status") == "BYPASS")
    eligible = sum(1 for r in records if r.get("cache_status") in ("HIT", "MISS"))
    actual_cost = round(sum(float(r.get("actual_cost_usd", 0.0)) for r in records), 6)
    savings_usd = round(baseline_cost_usd - actual_cost, 6)
    savings_pct = round((savings_usd / baseline_cost_usd) * 100.0, 2) if baseline_cost_usd > 0 else None

    model_dist: dict[str, int] = {}
    category_models: dict[str, dict[str, int]] = {}
    unsafe_cache_hits = 0
    for r in records:
        model = str(r.get("model", "unknown"))
        cat = str(r.get("category", "unknown"))
        model_dist[model] = model_dist.get(model, 0) + 1
        cat_bucket = category_models.setdefault(cat, {})
        cat_bucket[model] = cat_bucket.get(model, 0) + 1
        if r.get("cache_status") == "HIT" and r.get("cache_eligible_expected") is False:
            unsafe_cache_hits += 1

    router_latencies = [float(r.get("router_latency_ms", 0.0)) for r in records]
    e2e_latencies = [float(r.get("end_to_end_latency_ms", 0.0)) for r in records]

    # Deterministic keyword check (only meaningful in live mode; disclosed in report).
    checked = [r for r in records if r.get("expected_contains")]
    passed = 0
    for r in checked:
        text = str(r.get("output", "")).lower()
        if all(str(k).lower() in text for k in r["expected_contains"]):
            passed += 1

    return {
        "strategy": payload.get("strategy"),
        "cache_enabled": payload.get("cache_enabled", False),
        "mode": payload.get("mode"),
        "embedder_backend": payload.get("embedder_backend", "n/a"),
        "total_requests": total,
        "error_count": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "cache_hits": hits,
        "cache_bypasses": bypasses,
        "eligible_requests": eligible,
        "cache_hit_rate": round((hits / eligible) * 100.0, 2) if eligible else None,
        "unsafe_cache_hits": unsafe_cache_hits,
        "actual_cost_usd": actual_cost,
        "baseline_cost_usd": round(baseline_cost_usd, 6),
        "estimated_savings_usd": savings_usd,
        "savings_percent": savings_pct,
        "router_latency_ms_p50": percentile(router_latencies, 50),
        "router_latency_ms_p95": percentile(router_latencies, 95),
        "router_latency_ms_p99": percentile(router_latencies, 99),
        "e2e_latency_ms_p50": percentile(e2e_latencies, 50),
        "e2e_latency_ms_p95": percentile(e2e_latencies, 95),
        "e2e_latency_ms_p99": percentile(e2e_latencies, 99),
        "model_distribution": model_dist,
        "category_distribution": category_models,
        "deterministic_check_passed": passed,
        "deterministic_check_total": len(checked),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RouteGuard evaluation outputs")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("evals/results/comparison.json"))
    args = parser.parse_args()

    baseline_payload = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline_cost = sum(float(r.get("actual_cost_usd", 0.0)) for r in baseline_payload.get("records", []))

    summaries = [summarize_run(baseline_payload, baseline_cost)]
    for run_path in args.runs:
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        summaries.append(summarize_run(payload, baseline_cost))

    report = {
        "pricing_version": baseline_payload.get("pricing_version"),
        "pricing_is_placeholder": baseline_payload.get("pricing_is_placeholder"),
        "dataset_path": baseline_payload.get("dataset_path"),
        "caveat": (
            "If mode='mock' or pricing_is_placeholder=true, treat cost figures strictly "
            "as pipeline verification numbers, NOT real-world production savings claims."
        ),
        "summaries": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Pricing version: {report['pricing_version']} (placeholder={report['pricing_is_placeholder']})")
    print(f"{'Strategy':<14} {'Cache':<6} {'Cost USD':>10} {'Savings %':>10} {'Hit %':>8} {'Unsafe':>7} {'Router p95ms':>13}")
    for s in summaries:
        sav = f"{s['savings_percent']:.2f}" if s["savings_percent"] is not None else "n/a"
        hit = f"{s['cache_hit_rate']:.2f}" if s["cache_hit_rate"] is not None else "n/a"
        print(
            f"{str(s['strategy']):<14} {str(s['cache_enabled']):<6} {s['actual_cost_usd']:>10.6f} "
            f"{sav:>10} {hit:>8} {s['unsafe_cache_hits']:>7} {s['router_latency_ms_p95']:>13.3f}"
        )


if __name__ == "__main__":
    main()

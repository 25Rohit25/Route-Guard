"""Run the evaluation dataset through RouteGuard (rule router, cache-off, or cache-on)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.core.cache import SemanticCache
from app.core.config import load_pricing_config, load_routes_config
from app.core.cost_guard import CostGuard
from app.core.embedder import build_embedder
from app.core.providers import MockProviderAdapter, OpenAICompatibleAdapter
from app.core.router import RuleRouter, SemanticRouter
from app.schemas.chat import ChatCompletionRequest, ChatMessage
from evals.run_baseline import load_dataset


async def run_routeguard(
    dataset_path: Path,
    routes_path: Path,
    pricing_path: Path,
    output_path: Path,
    strategy: str = "routeguard",
    cache_enabled: bool = True,
    mode: str = "mock",
    embedder_backend: str = "hash",
    base_url: str = "https://api.openai.com/v1",
    api_key: str = "",
) -> dict[str, Any]:
    routes_cfg = load_routes_config(routes_path)
    pricing_cfg = load_pricing_config(pricing_path)
    cost_guard = CostGuard(pricing=pricing_cfg, baseline_model=routes_cfg.baseline_model)
    embedder = build_embedder(backend=embedder_backend)
    rule_router = RuleRouter(routes_cfg)
    semantic_router = SemanticRouter(routes_cfg, embedder)
    cache = SemanticCache(
        redis_client=None,
        similarity_threshold=routes_cfg.cache_similarity_threshold,
        enabled=cache_enabled,
    )
    adapter = (
        MockProviderAdapter(name="mock-routeguard")
        if mode == "mock"
        else OpenAICompatibleAdapter(name="primary", base_url=base_url, api_key=api_key)
    )

    dataset = load_dataset(dataset_path)
    results: list[dict[str, Any]] = []
    cache_ver = f"{routes_cfg.version}:auto"

    for row in dataset:
        req = ChatCompletionRequest(
            model="auto",
            messages=[ChatMessage(role="user", content=row["prompt"])],
            temperature=0.0,
        )
        t0 = time.perf_counter()
        embedding = embedder.embed(row["prompt"])
        lookup = await cache.lookup("eval-tenant", req, cache_ver, embedding)

        if lookup.status == "HIT" and lookup.response is not None:
            router_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            usage = lookup.response.usage
            in_tok = usage.prompt_tokens if usage else 0
            out_tok = usage.completion_tokens if usage else 0
            model_used = lookup.cached_model or lookup.response.model
            cost = cost_guard.calculate_cost_breakdown(model_used, in_tok, out_tok, cache_hit=True, is_estimate=True)
            results.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "strategy": strategy,
                    "model": model_used,
                    "route_name": f"cache_{lookup.match_type or 'exact'}",
                    "route_reason": lookup.reason,
                    "cache_status": "HIT",
                    "cache_eligible_expected": row.get("cache_eligible", True),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "actual_cost_usd": cost.actual_cost_usd,
                    "baseline_cost_usd": cost.baseline_cost_usd,
                    "router_latency_ms": router_ms,
                    "end_to_end_latency_ms": router_ms,
                    "output": lookup.response.choices[0].message.content if lookup.response.choices else "",
                    "expected_contains": row.get("expected_contains", []),
                    "error": None,
                }
            )
            continue

        decision = (
            rule_router.route(req.messages, "auto")
            if strategy == "rule_router"
            else semantic_router.route(req.messages, "auto", query_vector=embedding)
        )
        router_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        resp, usage_est = await adapter.complete(req, model=decision.selected_model, request_id=row["id"])
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if lookup.status == "MISS" and cache_enabled:
            await cache.store("eval-tenant", req, cache_ver, embedding, resp)

        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        cost = cost_guard.calculate_cost_breakdown(
            model=decision.selected_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_hit=False,
            is_estimate=usage_est,
        )
        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "strategy": strategy,
                "model": decision.selected_model,
                "route_name": decision.route_name,
                "route_reason": decision.reason,
                "cache_status": lookup.status,
                "cache_eligible_expected": row.get("cache_eligible", True),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "actual_cost_usd": cost.actual_cost_usd,
                "baseline_cost_usd": cost.baseline_cost_usd,
                "router_latency_ms": router_ms,
                "end_to_end_latency_ms": e2e_ms,
                "output": resp.choices[0].message.content if resp.choices else "",
                "expected_contains": row.get("expected_contains", []),
                "error": None,
            }
        )

    payload = {
        "strategy": strategy,
        "cache_enabled": cache_enabled,
        "mode": mode,
        "embedder_backend": embedder.backend_name,
        "dataset_path": str(dataset_path),
        "pricing_version": pricing_cfg.version,
        "pricing_is_placeholder": pricing_cfg.is_placeholder,
        "baseline_model": routes_cfg.baseline_model,
        "records": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RouteGuard strategy evaluation")
    parser.add_argument("--dataset", type=Path, default=Path("evals/dataset.jsonl"))
    parser.add_argument("--routes", type=Path, default=Path("config/routes.yaml"))
    parser.add_argument("--pricing", type=Path, default=Path("config/pricing.yaml"))
    parser.add_argument("--strategy", choices=["rule_router", "routeguard"], default="routeguard")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--embedder", choices=["auto", "hash", "fastembed"], default="hash")
    parser.add_argument("--output", type=Path, default=Path("evals/results/routeguard.json"))
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()
    asyncio.run(
        run_routeguard(
            dataset_path=args.dataset,
            routes_path=args.routes,
            pricing_path=args.pricing,
            output_path=args.output,
            strategy=args.strategy,
            cache_enabled=not args.no_cache,
            mode=args.mode,
            embedder_backend=args.embedder,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    )
    print(f"Wrote {args.strategy} results to {args.output}")


if __name__ == "__main__":
    main()

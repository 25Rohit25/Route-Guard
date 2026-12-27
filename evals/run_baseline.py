"""Run every evaluation prompt against the configured strong baseline model."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.core.config import load_pricing_config, load_routes_config
from app.core.cost_guard import CostGuard
from app.core.providers import MockProviderAdapter, OpenAICompatibleAdapter
from app.schemas.chat import ChatCompletionRequest, ChatMessage


def load_dataset(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def run_baseline(
    dataset_path: Path,
    routes_path: Path,
    pricing_path: Path,
    output_path: Path,
    mode: str = "mock",
    base_url: str = "https://api.openai.com/v1",
    api_key: str = "",
) -> dict[str, Any]:
    routes_cfg = load_routes_config(routes_path)
    pricing_cfg = load_pricing_config(pricing_path)
    cost_guard = CostGuard(pricing=pricing_cfg, baseline_model=routes_cfg.baseline_model)
    dataset = load_dataset(dataset_path)

    adapter = (
        MockProviderAdapter(name="mock-baseline")
        if mode == "mock"
        else OpenAICompatibleAdapter(name="baseline", base_url=base_url, api_key=api_key)
    )

    results: list[dict[str, Any]] = []
    for row in dataset:
        req = ChatCompletionRequest(
            model=routes_cfg.baseline_model,
            messages=[ChatMessage(role="user", content=row["prompt"])],
            temperature=0.0,
        )
        t0 = time.perf_counter()
        resp, usage_est = await adapter.complete(req, model=routes_cfg.baseline_model, request_id=row["id"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        in_tok = resp.usage.prompt_tokens if resp.usage else 0
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        cost = cost_guard.calculate_cost_breakdown(
            model=routes_cfg.baseline_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_hit=False,
            is_estimate=usage_est,
        )
        results.append(
            {
                "id": row["id"],
                "category": row["category"],
                "strategy": "baseline",
                "model": routes_cfg.baseline_model,
                "cache_status": "MISS",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "actual_cost_usd": cost.actual_cost_usd,
                "baseline_cost_usd": cost.baseline_cost_usd,
                "router_latency_ms": 0.0,
                "end_to_end_latency_ms": latency_ms,
                "output": resp.choices[0].message.content if resp.choices else "",
                "expected_contains": row.get("expected_contains", []),
                "error": None,
            }
        )

    payload = {
        "strategy": "baseline",
        "mode": mode,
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
    parser = argparse.ArgumentParser(description="Run RouteGuard strong-model baseline evaluation")
    parser.add_argument("--dataset", type=Path, default=Path("evals/dataset.jsonl"))
    parser.add_argument("--routes", type=Path, default=Path("config/routes.yaml"))
    parser.add_argument("--pricing", type=Path, default=Path("config/pricing.yaml"))
    parser.add_argument("--output", type=Path, default=Path("evals/results/baseline.json"))
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()
    asyncio.run(
        run_baseline(
            dataset_path=args.dataset,
            routes_path=args.routes,
            pricing_path=args.pricing,
            output_path=args.output,
            mode=args.mode,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    )
    print(f"Wrote baseline results to {args.output}")


if __name__ == "__main__":
    main()

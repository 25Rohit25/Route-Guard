"""Prometheus metrics for RouteGuard hot path and cold path."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class MetricsRegistry:
    """Isolated Prometheus registry so tests and multi-app instances do not collide."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "routeguard_requests_total",
            "Total requests handled by RouteGuard",
            ["model", "cache_status", "status_code", "route_name"],
            registry=self.registry,
        )
        self.errors_total = Counter(
            "routeguard_errors_total",
            "Total failed requests by category",
            ["category"],
            registry=self.registry,
        )
        self.failovers_total = Counter(
            "routeguard_failovers_total",
            "Total requests that triggered provider failover",
            ["provider"],
            registry=self.registry,
        )
        self.router_latency_seconds = Histogram(
            "routeguard_router_latency_seconds",
            "Gateway routing/cache overhead excluding upstream provider response time",
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.end_to_end_latency_seconds = Histogram(
            "routeguard_end_to_end_latency_seconds",
            "Total request latency from gateway receipt to completion",
            ["cache_status"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "routeguard_tokens_total",
            "Token count processed by model and direction",
            ["model", "direction"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "routeguard_cost_usd_total",
            "Cumulative estimated actual spend in USD",
            ["model", "pricing_version"],
            registry=self.registry,
        )
        self.savings_usd_total = Counter(
            "routeguard_estimated_savings_usd_total",
            "Cumulative estimated savings versus documented baseline in USD",
            ["pricing_version"],
            registry=self.registry,
        )
        self.telemetry_queue_depth = Gauge(
            "routeguard_telemetry_queue_depth",
            "Current cold-path telemetry queue depth",
            registry=self.registry,
        )
        self.telemetry_dropped_total = Counter(
            "routeguard_telemetry_dropped_total",
            "Cold-path events dropped because the bounded queue was full",
            registry=self.registry,
        )
        self.telemetry_failures_total = Counter(
            "routeguard_telemetry_failures_total",
            "Cold-path worker job failures",
            ["job_type"],
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

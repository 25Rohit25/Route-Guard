"""Configuration loading for environment settings, routes, and versioned pricing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"
    app_version: str = "0.1.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    routes_config_path: str = "config/routes.yaml"
    pricing_config_path: str = "config/pricing.yaml"

    # Redis (semantic cache + atomic tenant budgets)
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "routeguard"
    cache_enabled: bool = True
    cache_default_ttl_seconds: int = Field(default=3600, ge=1)
    cache_similarity_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    cache_max_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    cache_fail_open: bool = True
    budget_fail_closed: bool = True

    # Database (durable usage ledger & evaluation records)
    database_url: str = "sqlite+aiosqlite:///./routeguard.db"

    # Embeddings
    embedding_backend: str = "auto"  # "auto" | "fastembed" | "hash"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Providers
    provider_mode: str = "openai_compatible"  # "openai_compatible" | "mock"
    provider_base_url: str = "https://api.openai.com/v1"
    provider_api_key: str = "replace-me"
    provider_timeout_connect_s: float = Field(default=5.0, gt=0)
    provider_timeout_read_s: float = Field(default=30.0, gt=0)
    provider_timeout_write_s: float = Field(default=10.0, gt=0)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    provider_backoff_base_s: float = Field(default=0.25, gt=0)
    provider_backoff_max_s: float = Field(default=4.0, gt=0)
    circuit_breaker_failure_threshold: int = Field(default=5, ge=1)
    circuit_breaker_recovery_s: float = Field(default=30.0, gt=0)

    failover_provider_base_url: str = ""
    failover_provider_api_key: str = ""
    default_fallback_model: str = "strong-model"
    baseline_model: str = "strong-model"

    # Security & limits
    max_request_body_bytes: int = Field(default=262_144, ge=1024)
    max_output_tokens: int = Field(default=4096, ge=1)
    max_concurrent_requests: int = Field(default=64, ge=1)
    bootstrap_api_keys: str = "demo-tenant:rg_dev_demo_key_change_me"
    admin_api_key: str = "rg_admin_dev_key_change_me"
    api_key_pepper: str = "change-me-pepper"

    # Cold path / observability
    telemetry_queue_maxsize: int = Field(default=1000, ge=10)
    shadow_eval_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    log_redact_prompts: bool = True

    def parse_bootstrap_keys(self) -> list[tuple[str, str]]:
        """Parse `tenant_id:raw_key` pairs from BOOTSTRAP_API_KEYS."""
        pairs: list[tuple[str, str]] = []
        for entry in self.bootstrap_api_keys.split(","):
            entry = entry.strip()
            if not entry or ":" not in entry:
                continue
            tenant_id, raw_key = entry.split(":", 1)
            tenant_id = tenant_id.strip()
            raw_key = raw_key.strip()
            if tenant_id and raw_key:
                pairs.append((tenant_id, raw_key))
        return pairs


@dataclass(frozen=True)
class RouteDefinition:
    """Single configured route category with example utterances."""

    name: str
    target_model: str
    provider: str
    examples: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class HeuristicConfig:
    """Deterministic heuristics combined with semantic similarity."""

    complex_min_chars: int = 1200
    complex_min_messages: int = 6
    code_block_routes_to_complex: bool = True
    complex_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutesConfig:
    """Loaded routing configuration from YAML."""

    version: str
    default_fallback_model: str
    baseline_model: str
    cache_similarity_threshold: float
    router_confidence_threshold: float
    router_confidence_margin: float
    heuristics: HeuristicConfig
    routes: tuple[RouteDefinition, ...]


@dataclass(frozen=True)
class ModelPricing:
    """Token price definition (USD per 1M tokens) for a single model."""

    model: str
    input_per_million: float
    output_per_million: float
    provider: str = "primary"
    tier: str = "unknown"


@dataclass(frozen=True)
class PricingConfig:
    """Versioned pricing table loaded from YAML."""

    version: str
    currency: str
    is_placeholder: bool
    models: dict[str, ModelPricing] = field(default_factory=dict)
    notes: str = ""


def _read_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {file_path}")
    return data


def load_routes_config(path: str | Path) -> RoutesConfig:
    """Load and validate routes configuration from a YAML file."""
    raw = _read_yaml(path)
    heuristics_raw = raw.get("heuristics") or {}
    heuristics = HeuristicConfig(
        complex_min_chars=int(heuristics_raw.get("complex_min_chars", 1200)),
        complex_min_messages=int(heuristics_raw.get("complex_min_messages", 6)),
        code_block_routes_to_complex=bool(heuristics_raw.get("code_block_routes_to_complex", True)),
        complex_keywords=tuple(str(k).lower() for k in heuristics_raw.get("complex_keywords", [])),
    )

    routes: list[RouteDefinition] = []
    for item in raw.get("routes") or []:
        routes.append(
            RouteDefinition(
                name=str(item["name"]),
                target_model=str(item["target_model"]),
                provider=str(item.get("provider", "primary")),
                examples=tuple(str(e) for e in item.get("examples") or []),
                description=str(item.get("description", "")),
            )
        )

    if not routes:
        raise ValueError("routes.yaml must define at least one route")

    return RoutesConfig(
        version=str(raw.get("version", "unversioned")),
        default_fallback_model=str(raw.get("default_fallback_model", "strong-model")),
        baseline_model=str(raw.get("baseline_model", raw.get("default_fallback_model", "strong-model"))),
        cache_similarity_threshold=float(raw.get("cache_similarity_threshold", 0.95)),
        router_confidence_threshold=float(raw.get("router_confidence_threshold", 0.78)),
        router_confidence_margin=float(raw.get("router_confidence_margin", 0.05)),
        heuristics=heuristics,
        routes=tuple(routes),
    )


def load_pricing_config(path: str | Path) -> PricingConfig:
    """Load and validate versioned token pricing configuration from YAML."""
    raw = _read_yaml(path)
    models: dict[str, ModelPricing] = {}
    for model_id, entry in (raw.get("models") or {}).items():
        input_rate = float(entry["input_per_million"])
        output_rate = float(entry["output_per_million"])
        if input_rate < 0 or output_rate < 0:
            raise ValueError(f"Pricing rates must be non-negative for model '{model_id}'")
        models[str(model_id)] = ModelPricing(
            model=str(model_id),
            input_per_million=input_rate,
            output_per_million=output_rate,
            provider=str(entry.get("provider", "primary")),
            tier=str(entry.get("tier", "unknown")),
        )

    if not models:
        raise ValueError("pricing.yaml must define at least one model")

    return PricingConfig(
        version=str(raw.get("version", "unversioned")),
        currency=str(raw.get("currency", "USD")),
        is_placeholder=bool(raw.get("is_placeholder", False)),
        models=models,
        notes=str(raw.get("notes", "")),
    )

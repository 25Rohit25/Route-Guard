"""Pydantic request and response schemas for RouteGuard's OpenAI-compatible API."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    """Single message in an OpenAI-style chat conversation."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = ""
    name: str | None = None
    tool_call_id: str | None = None

    def text_content(self) -> str:
        """Return plain text content extracted safely from string or multimodal parts."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        chunks: list[str] = []
        for part in self.content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return " ".join(chunks)


class ChatCompletionRequest(BaseModel):
    """Supported subset of POST /v1/chat/completions.

    Unsupported provider-specific fields are ignored or documented rather than
    silently altering tenant identity (any body `tenant_id` is strictly ignored).
    """

    model_config = ConfigDict(extra="ignore")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    user: str | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("messages")
    @classmethod
    def validate_non_empty_content(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        if not any(msg.text_content().strip() for msg in value):
            raise ValueError("At least one message must contain non-empty text content")
        return value


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class UsageStats(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ChatCompletionResponse(BaseModel):
    """Normalized OpenAI-compatible chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageStats | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "routeguard"
    route: str | None = None


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class DependencyStatus(BaseModel):
    status: Literal["ok", "degraded", "error"]
    detail: str = ""


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    dependencies: dict[str, DependencyStatus]


class UsageSummaryResponse(BaseModel):
    tenant_id: str | None = None
    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_bypasses: int = 0
    error_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_baseline_cost_usd: float = 0.0
    estimated_savings_usd: float = 0.0
    savings_percent: float | None = None
    pricing_versions: list[str] = Field(default_factory=list)
    model_distribution: dict[str, int] = Field(default_factory=dict)
    avg_router_latency_ms: float = 0.0
    avg_end_to_end_latency_ms: float = 0.0
    budget_remaining_usd: float | None = None

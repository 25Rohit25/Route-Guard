"""Unit tests for retries, failover, circuit breaker, and malformed response handling."""

import asyncio

import httpx
import pytest

from app.core.providers import (
    CircuitBreaker,
    OpenAICompatibleAdapter,
    ProviderError,
    ResilientProviderExecutor,
)
from app.schemas.chat import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageStats,
)


def _req() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hello")],
        temperature=0.0,
    )


def _ok_resp(model: str) -> tuple[ChatCompletionResponse, bool]:
    return (
        ChatCompletionResponse(
            id="chatcmpl-ok",
            model=model,
            choices=[ChatChoice(index=0, message=ChatChoiceMessage(content="Hi"))],
            usage=UsageStats(prompt_tokens=2, completion_tokens=1, total_tokens=3),
        ),
        False,
    )


class FlakyAdapter:
    def __init__(self, name: str, errors: list[ProviderError]):
        self.name = name
        self._errors = list(errors)
        self.calls = 0

    async def complete(self, request, model, request_id):
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return _ok_resp(model)


def test_executor_retries_429_and_succeeds() -> None:
    async def _run() -> None:
        primary = FlakyAdapter(
            "primary",
            [ProviderError("rate limited", provider="primary", status_code=429, retryable=True, retry_after_s=0.001, category="rate_limit")],
        )
        executor = ResilientProviderExecutor(
            providers={"primary": primary},
            default_fallback_model="strong-model",
            max_retries=2,
            backoff_base_s=0.001,
            backoff_max_s=0.01,
        )
        result = await executor.execute(_req(), "primary", "low-cost-model", "req-1")
        assert primary.calls == 2
        assert result.used_failover is False
        assert len(result.attempts) == 2

    asyncio.run(_run())


def test_executor_fails_over_after_bounded_retries() -> None:
    async def _run() -> None:
        primary = FlakyAdapter(
            "primary",
            [
                ProviderError("503", provider="primary", status_code=503, retryable=True, category="server_error"),
                ProviderError("503", provider="primary", status_code=503, retryable=True, category="server_error"),
            ],
        )
        failover = FlakyAdapter("failover", [])
        executor = ResilientProviderExecutor(
            providers={"primary": primary, "failover": failover},
            default_fallback_model="strong-model",
            failover_provider_name="failover",
            max_retries=1,
            backoff_base_s=0.001,
            backoff_max_s=0.01,
        )
        result = await executor.execute(_req(), "primary", "low-cost-model", "req-2")
        assert primary.calls == 2
        assert failover.calls == 1
        assert result.used_failover is True
        assert result.provider == "failover"

    asyncio.run(_run())


def test_circuit_breaker_opens_after_threshold() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=60.0)
    assert cb.allow_request() is True
    cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()
    assert cb.state == "open"
    assert cb.allow_request() is False


def test_openai_adapter_handles_malformed_json_payload() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            adapter = OpenAICompatibleAdapter(
                name="primary",
                base_url="https://mock.local/v1",
                api_key="test",
                client=client,
            )
            with pytest.raises(ProviderError) as exc_info:
                await adapter.complete(_req(), "low-cost-model", "req-malformed")
            assert exc_info.value.category == "malformed_response"
            assert exc_info.value.retryable is False

    asyncio.run(_run())

"""Provider adapters, timeouts, bounded retries, circuit breaker, and failover."""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.core.cost_guard import estimate_tokens_from_text
from app.schemas.chat import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    UsageStats,
)

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ProviderError(Exception):
    """Normalized provider failure."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after_s: float | None = None,
        category: str = "provider_error",
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.category = category


@dataclass(frozen=True)
class ProviderAttempt:
    """Recorded metadata for one upstream call attempt."""

    provider: str
    model: str
    attempt: int
    succeeded: bool
    latency_ms: float
    status_code: int | None = None
    error_category: str | None = None


@dataclass(frozen=True)
class ProviderCallResult:
    """Normalized response plus complete retry/failover attempt history."""

    response: ChatCompletionResponse
    provider: str
    model: str
    used_failover: bool
    attempts: list[ProviderAttempt] = field(default_factory=list)
    total_latency_ms: float = 0.0
    usage_is_estimate: bool = False


class CircuitBreaker:
    """Simple per-provider circuit breaker (`closed` -> `open` -> `half_open`)."""

    def __init__(self, failure_threshold: int = 5, recovery_seconds: float = 30.0) -> None:
        self._threshold = failure_threshold
        self._recovery_s = recovery_seconds
        self._failures = 0
        self._opened_at: float | None = None
        self._state: str = "closed"

    @property
    def state(self) -> str:
        if self._state == "open" and self._opened_at is not None:
            if (time.monotonic() - self._opened_at) >= self._recovery_s:
                return "half_open"
        return self._state

    def allow_request(self) -> bool:
        current = self.state
        if current == "half_open":
            self._state = "half_open"
            return True
        return current != "open"

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._state = "closed"

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._state = "open"
            self._opened_at = time.monotonic()


class ProviderAdapter(Protocol):
    name: str

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str,
        request_id: str,
    ) -> tuple[ChatCompletionResponse, bool]:
        """Return `(normalized_response, usage_is_estimate)`."""
        ...


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value.strip())
        return max(0.0, min(seconds, 10.0))
    except ValueError:
        return None


class OpenAICompatibleAdapter:
    """Calls any OpenAI-compatible `/chat/completions` endpoint using httpx."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        timeout_connect_s: float = 5.0,
        timeout_read_s: float = 30.0,
        timeout_write_s: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = httpx.Timeout(
            connect=timeout_connect_s,
            read=timeout_read_s,
            write=timeout_write_s,
            pool=timeout_connect_s,
        )
        self._client = client

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str,
        request_id: str,
    ) -> tuple[ChatCompletionResponse, bool]:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Request-Id": request_id,
        }
        payload: dict[str, object] = {
            "model": model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "temperature": request.temperature,
            "stream": False,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.tools is not None:
            payload["tools"] = request.tools
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice

        async def _send(http_client: httpx.AsyncClient) -> httpx.Response:
            return await http_client.post(url, headers=headers, json=payload)

        try:
            if self._client is not None:
                resp = await _send(self._client)
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resp = await _send(client)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream timeout calling provider '{self.name}'",
                provider=self.name,
                retryable=True,
                category="timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Transport error calling provider '{self.name}': {exc.__class__.__name__}",
                provider=self.name,
                retryable=True,
                category="network_error",
            ) from exc

        if resp.status_code >= 400:
            retryable = resp.status_code in _RETRYABLE_STATUS_CODES
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            category = "rate_limit" if resp.status_code == 429 else (
                "server_error" if resp.status_code >= 500 else "client_error"
            )
            raise ProviderError(
                f"Provider '{self.name}' returned HTTP {resp.status_code}",
                provider=self.name,
                status_code=resp.status_code,
                retryable=retryable,
                retry_after_s=retry_after,
                category=category,
            )

        try:
            data = resp.json()
            choices_raw = data.get("choices")
            if not isinstance(choices_raw, list) or not choices_raw:
                raise ValueError("Missing non-empty 'choices' array")
            first = choices_raw[0]
            content = str(first["message"]["content"])
            finish_reason = str(first.get("finish_reason") or "stop")
        except Exception as exc:
            raise ProviderError(
                f"Malformed response payload from provider '{self.name}'",
                provider=self.name,
                status_code=resp.status_code,
                retryable=False,
                category="malformed_response",
            ) from exc

        usage_raw = data.get("usage")
        usage_is_estimate = False
        if isinstance(usage_raw, dict) and "prompt_tokens" in usage_raw and "completion_tokens" in usage_raw:
            prompt_tokens = int(usage_raw["prompt_tokens"])
            completion_tokens = int(usage_raw["completion_tokens"])
            total_tokens = int(usage_raw.get("total_tokens", prompt_tokens + completion_tokens))
        else:
            prompt_text = " ".join(m.text_content() for m in request.messages)
            prompt_tokens = estimate_tokens_from_text(prompt_text)
            completion_tokens = estimate_tokens_from_text(content)
            total_tokens = prompt_tokens + completion_tokens
            usage_is_estimate = True

        normalized = ChatCompletionResponse(
            id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            created=int(data.get("created") or int(time.time())),
            model=str(data.get("model") or model),
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatChoiceMessage(content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )
        return normalized, usage_is_estimate


class MockProviderAdapter:
    """Deterministic local provider adapter for offline demos, tests, and evals."""

    def __init__(self, name: str = "mock-primary", simulated_latency_ms: float = 0.0) -> None:
        self.name = name
        self._simulated_latency_ms = simulated_latency_ms
        self.call_count = 0

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str,
        request_id: str,
    ) -> tuple[ChatCompletionResponse, bool]:
        self.call_count += 1
        if self._simulated_latency_ms > 0:
            await asyncio.sleep(self._simulated_latency_ms / 1000.0)

        prompt_text = "\n".join(m.text_content() for m in request.messages).strip()
        latest_user = ""
        for msg in reversed(request.messages):
            if msg.role == "user":
                latest_user = msg.text_content().strip()
                break

        content = (
            f"[mock:{self.name}:{model}] Handled request ({len(latest_user)} chars): "
            f"{latest_user[:160]}"
        )
        prompt_tokens = estimate_tokens_from_text(prompt_text)
        completion_tokens = estimate_tokens_from_text(content)
        response = ChatCompletionResponse(
            id=f"chatcmpl-mock-{uuid.uuid4().hex[:10]}",
            created=int(time.time()),
            model=model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatChoiceMessage(content=content),
                    finish_reason="stop",
                )
            ],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )
        return response, True


class ResilientProviderExecutor:
    """Executes provider calls with retries, jittered backoff, circuit breaker, and failover."""

    def __init__(
        self,
        providers: dict[str, ProviderAdapter],
        default_fallback_model: str,
        failover_provider_name: str | None = None,
        max_retries: int = 2,
        backoff_base_s: float = 0.25,
        backoff_max_s: float = 4.0,
        circuit_failure_threshold: int = 5,
        circuit_recovery_s: float = 30.0,
    ) -> None:
        self._providers = providers
        self._fallback_model = default_fallback_model
        self._failover_provider = failover_provider_name
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._backoff_max_s = backoff_max_s
        self._breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(circuit_failure_threshold, circuit_recovery_s)
            for name in providers
        }

    def breaker_state(self, provider_name: str) -> str:
        breaker = self._breakers.get(provider_name)
        return breaker.state if breaker else "unknown"

    def _backoff_delay(self, attempt_index: int, retry_after_s: float | None) -> float:
        if retry_after_s is not None:
            return min(retry_after_s, self._backoff_max_s)
        exp = min(self._backoff_max_s, self._backoff_base_s * (2 ** attempt_index))
        return round(random.uniform(0.5 * exp, exp), 4)

    async def execute(
        self,
        request: ChatCompletionRequest,
        primary_provider: str,
        primary_model: str,
        request_id: str,
    ) -> ProviderCallResult:
        started = time.perf_counter()
        attempts: list[ProviderAttempt] = []
        plan: list[tuple[str, str, bool]] = [(primary_provider, primary_model, False)]

        if self._failover_provider and self._failover_provider in self._providers:
            if self._failover_provider != primary_provider or self._fallback_model != primary_model:
                plan.append((self._failover_provider, self._fallback_model, True))

        last_error: ProviderError | None = None
        for provider_name, model_name, is_failover in plan:
            adapter = self._providers.get(provider_name)
            if adapter is None:
                continue
            breaker = self._breakers.setdefault(provider_name, CircuitBreaker())
            if not breaker.allow_request():
                logger.warning("Circuit open for provider '%s'; skipping", provider_name)
                last_error = ProviderError(
                    f"Circuit breaker open for provider '{provider_name}'",
                    provider=provider_name,
                    retryable=True,
                    category="circuit_open",
                )
                attempts.append(
                    ProviderAttempt(
                        provider=provider_name,
                        model=model_name,
                        attempt=0,
                        succeeded=False,
                        latency_ms=0.0,
                        error_category="circuit_open",
                    )
                )
                continue

            for attempt_idx in range(self._max_retries + 1):
                attempt_start = time.perf_counter()
                try:
                    response, usage_est = await adapter.complete(
                        request=request,
                        model=model_name,
                        request_id=request_id,
                    )
                    breaker.record_success()
                    attempt_ms = (time.perf_counter() - attempt_start) * 1000.0
                    attempts.append(
                        ProviderAttempt(
                            provider=provider_name,
                            model=model_name,
                            attempt=attempt_idx + 1,
                            succeeded=True,
                            latency_ms=round(attempt_ms, 3),
                            status_code=200,
                        )
                    )
                    total_ms = (time.perf_counter() - started) * 1000.0
                    return ProviderCallResult(
                        response=response,
                        provider=provider_name,
                        model=response.model,
                        used_failover=is_failover,
                        attempts=attempts,
                        total_latency_ms=round(total_ms, 3),
                        usage_is_estimate=usage_est,
                    )
                except ProviderError as exc:
                    attempt_ms = (time.perf_counter() - attempt_start) * 1000.0
                    last_error = exc
                    attempts.append(
                        ProviderAttempt(
                            provider=provider_name,
                            model=model_name,
                            attempt=attempt_idx + 1,
                            succeeded=False,
                            latency_ms=round(attempt_ms, 3),
                            status_code=exc.status_code,
                            error_category=exc.category,
                        )
                    )
                    if exc.retryable:
                        breaker.record_failure()
                    if not exc.retryable or attempt_idx >= self._max_retries:
                        break
                    await asyncio.sleep(self._backoff_delay(attempt_idx, exc.retry_after_s))

        if last_error is not None:
            raise last_error
        raise ProviderError(
            "No configured providers available",
            provider="none",
            retryable=False,
            category="no_provider",
        )

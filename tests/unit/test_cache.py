"""Unit tests for semantic cache safety, tenant isolation, TTL, and Redis failure bypass."""

import asyncio

from app.core.cache import SemanticCache, check_cache_eligibility
from app.core.embedder import DeterministicHashEmbedder
from app.schemas.chat import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageStats,
)


def _sample_response(model: str = "low-cost-model", content: str = "Paris") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test-1",
        model=model,
        choices=[ChatChoice(index=0, message=ChatChoiceMessage(content=content))],
        usage=UsageStats(prompt_tokens=10, completion_tokens=4, total_tokens=14),
    )


def test_cache_eligibility_blocks_unsafe_requests() -> None:
    safe_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="What is the capital of France?")],
        temperature=0.0,
    )
    assert check_cache_eligibility(safe_req).eligible is True

    personal_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="What is my account balance?")],
        temperature=0.0,
    )
    assert check_cache_eligibility(personal_req).eligible is False

    time_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="What is the weather today?")],
        temperature=0.0,
    )
    assert check_cache_eligibility(time_req).eligible is False

    high_temp = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="What is the capital of France?")],
        temperature=0.9,
    )
    assert check_cache_eligibility(high_temp).eligible is False

    assert check_cache_eligibility(safe_req, cache_control_header="no-store").eligible is False


def test_cache_isolates_tenants_and_multi_turn_conversations() -> None:
    async def _run() -> None:
        embedder = DeterministicHashEmbedder()
        cache = SemanticCache(redis_client=None, similarity_threshold=0.95)
        req = ChatCompletionRequest(
            model="auto",
            messages=[ChatMessage(role="user", content="What is the capital of France?")],
            temperature=0.0,
        )
        vec = embedder.embed("What is the capital of France?")
        await cache.store("tenant-a", req, "v1:auto", vec, _sample_response())

        hit_a = await cache.lookup("tenant-a", req, "v1:auto", vec)
        assert hit_a.status == "HIT"
        assert hit_a.match_type == "exact"

        miss_b = await cache.lookup("tenant-b", req, "v1:auto", vec)
        assert miss_b.status == "MISS"

        # Multi-turn requests with identical last message must not collide.
        conv_1 = ChatCompletionRequest(
            model="auto",
            messages=[
                ChatMessage(role="user", content="Topic: physics"),
                ChatMessage(role="user", content="Summarize it."),
            ],
            temperature=0.0,
        )
        conv_2 = ChatCompletionRequest(
            model="auto",
            messages=[
                ChatMessage(role="user", content="Topic: finance"),
                ChatMessage(role="user", content="Summarize it."),
            ],
            temperature=0.0,
        )
        v_last = embedder.embed("Summarize it.")
        await cache.store("tenant-a", conv_1, "v1:auto", v_last, _sample_response(content="Physics summary"))
        miss_conv_2 = await cache.lookup("tenant-a", conv_2, "v1:auto", v_last)
        assert miss_conv_2.status == "MISS"

    asyncio.run(_run())


def test_cache_degrades_gracefully_when_redis_errors() -> None:
    class BrokenRedis:
        async def get(self, _key: str):
            raise ConnectionError("redis down")

        async def set(self, *_args, **_kwargs):
            raise ConnectionError("redis down")

    async def _run() -> None:
        embedder = DeterministicHashEmbedder()
        cache = SemanticCache(redis_client=BrokenRedis(), fail_open=True)
        req = ChatCompletionRequest(
            model="auto",
            messages=[ChatMessage(role="user", content="What is the capital of France?")],
            temperature=0.0,
        )
        vec = embedder.embed("What is the capital of France?")
        result = await cache.lookup("tenant-a", req, "v1:auto", vec)
        assert result.status == "BYPASS"
        assert result.reason == "cache_unavailable_fail_open"
        assert await cache.store("tenant-a", req, "v1:auto", vec, _sample_response()) is False

    asyncio.run(_run())

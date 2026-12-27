"""Tenant-isolated exact + semantic cache with strict safety eligibility checks.

Supports Redis (exact hash keys + per-tenant vector index records with TTL) and an
in-memory TTL fallback for unit tests / local runs without Redis.
When Redis is unavailable and `fail_open=True`, lookups degrade gracefully to BYPASS.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.embedder import cosine_similarity
from app.core.router import compute_context_signature
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)

# Patterns indicating personalized, private, time-sensitive, or state-dependent requests.
_UNSAFE_CACHE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(my account|my order|my password|my balance|my invoice|my profile)\b", re.I),
    re.compile(r"\b(today|tonight|right now|current time|latest news|live price|stock price|weather)\b", re.I),
    re.compile(r"\b(ssn|social security|credit card|api[_ -]?key|secret token|bearer )\b", re.I),
    re.compile(r"\b(this morning|yesterday|tomorrow|this week)\b", re.I),
)


@dataclass(frozen=True)
class CacheEligibility:
    eligible: bool
    reason: str


@dataclass(frozen=True)
class CacheLookupResult:
    status: str  # "HIT" | "MISS" | "BYPASS"
    match_type: str | None = None  # "exact" | "semantic" | None
    similarity: float | None = None
    response: ChatCompletionResponse | None = None
    cached_model: str | None = None
    reason: str = ""


def check_cache_eligibility(
    request: ChatCompletionRequest,
    max_temperature: float = 0.2,
    cache_control_header: str | None = None,
) -> CacheEligibility:
    """Decide whether a request is safe to look up and store in the cache."""
    if request.stream:
        return CacheEligibility(False, "streaming_request")
    if request.tools or request.tool_choice:
        return CacheEligibility(False, "tool_use_request")
    if request.temperature > max_temperature:
        return CacheEligibility(False, f"temperature_above_max:{request.temperature}")
    if cache_control_header:
        lowered = cache_control_header.lower()
        if "no-store" in lowered or "no-cache" in lowered:
            return CacheEligibility(False, "cache_control_bypass")
    if request.user:
        return CacheEligibility(False, "end_user_scoped_request")
    if request.metadata and request.metadata.get("cache") is False:
        return CacheEligibility(False, "metadata_cache_disabled")

    for msg in request.messages:
        text = msg.text_content()
        for pattern in _UNSAFE_CACHE_PATTERNS:
            if pattern.search(text):
                return CacheEligibility(False, f"unsafe_pattern:{pattern.pattern[:28]}")

    return CacheEligibility(True, "eligible")


@dataclass
class _MemoryCacheEntry:
    exact_key: str
    tenant_id: str
    model_version: str
    context_hash: str
    embedding: np.ndarray
    response_json: str
    cached_model: str
    expires_at: float


class SemanticCache:
    """Two-tier tenant-namespaced cache: exact match first, then semantic vector match."""

    def __init__(
        self,
        redis_client: Any | None = None,
        key_prefix: str = "routeguard",
        default_ttl_seconds: int = 3600,
        similarity_threshold: float = 0.95,
        max_temperature: float = 0.2,
        fail_open: bool = True,
        enabled: bool = True,
        max_semantic_scan: int = 200,
    ) -> None:
        self._redis = redis_client
        self._prefix = key_prefix
        self._ttl = default_ttl_seconds
        self._threshold = similarity_threshold
        self._max_temp = max_temperature
        self._fail_open = fail_open
        self._enabled = enabled
        self._max_semantic_scan = max_semantic_scan
        self._memory_exact: dict[str, _MemoryCacheEntry] = {}
        self._memory_vectors: dict[str, list[_MemoryCacheEntry]] = {}

    def _exact_redis_key(self, tenant_id: str, model_version: str, sig: str) -> str:
        return f"{self._prefix}:cache:exact:{tenant_id}:{model_version}:{sig}"

    def _vec_index_redis_key(self, tenant_id: str, model_version: str) -> str:
        return f"{self._prefix}:cache:vecidx:{tenant_id}:{model_version}"

    def _vec_entry_redis_key(self, tenant_id: str, model_version: str, sig: str) -> str:
        return f"{self._prefix}:cache:vec:{tenant_id}:{model_version}:{sig}"

    def _namespace(self, tenant_id: str, model_version: str) -> str:
        return f"{tenant_id}::{model_version}"

    async def lookup(
        self,
        tenant_id: str,
        request: ChatCompletionRequest,
        model_version: str,
        embedding: np.ndarray,
        cache_control_header: str | None = None,
    ) -> CacheLookupResult:
        if not self._enabled:
            return CacheLookupResult(status="BYPASS", reason="cache_disabled")

        eligibility = check_cache_eligibility(
            request=request,
            max_temperature=self._max_temp,
            cache_control_header=cache_control_header,
        )
        if not eligibility.eligible:
            return CacheLookupResult(status="BYPASS", reason=eligibility.reason)

        # Single-turn semantic reuse is safest; multi-turn conversations require exact
        # conversation signature match to prevent cross-context false hits.
        allow_semantic = len(request.messages) == 1
        sig = compute_context_signature(
            messages=request.messages,
            model_version=model_version,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
        )

        if self._redis is not None:
            try:
                return await self._lookup_redis(
                    tenant_id=tenant_id,
                    model_version=model_version,
                    sig=sig,
                    embedding=embedding,
                    allow_semantic=allow_semantic,
                )
            except Exception as exc:
                logger.warning("Redis cache lookup failed (%s)", exc.__class__.__name__)
                if self._fail_open:
                    return CacheLookupResult(status="BYPASS", reason="cache_unavailable_fail_open")
                raise

        return self._lookup_memory(
            tenant_id=tenant_id,
            model_version=model_version,
            sig=sig,
            embedding=embedding,
            allow_semantic=allow_semantic,
        )

    async def _lookup_redis(
        self,
        tenant_id: str,
        model_version: str,
        sig: str,
        embedding: np.ndarray,
        allow_semantic: bool,
    ) -> CacheLookupResult:
        exact_key = self._exact_redis_key(tenant_id, model_version, sig)
        raw_exact = await self._redis.get(exact_key)
        if raw_exact:
            parsed = json.loads(raw_exact)
            response = ChatCompletionResponse.model_validate(parsed["response"])
            return CacheLookupResult(
                status="HIT",
                match_type="exact",
                similarity=1.0,
                response=response,
                cached_model=parsed.get("cached_model", response.model),
                reason="exact_match",
            )

        if not allow_semantic:
            return CacheLookupResult(status="MISS", reason="multi_turn_exact_miss")

        idx_key = self._vec_index_redis_key(tenant_id, model_version)
        entry_keys = await self._redis.lrange(idx_key, 0, self._max_semantic_scan - 1)
        if not entry_keys:
            return CacheLookupResult(status="MISS", reason="empty_semantic_index")

        best_score = -1.0
        best_payload: dict[str, Any] | None = None
        for entry_key in entry_keys:
            key_str = entry_key.decode("utf-8") if isinstance(entry_key, bytes) else str(entry_key)
            raw_entry = await self._redis.get(key_str)
            if not raw_entry:
                continue
            payload = json.loads(raw_entry)
            if payload.get("tenant_id") != tenant_id:
                continue
            stored_vec = np.asarray(payload["embedding"], dtype=np.float32)
            score = cosine_similarity(embedding, stored_vec)
            if score > best_score:
                best_score = score
                best_payload = payload

        if best_payload is not None and best_score >= self._threshold:
            response = ChatCompletionResponse.model_validate(best_payload["response"])
            return CacheLookupResult(
                status="HIT",
                match_type="semantic",
                similarity=round(best_score, 4),
                response=response,
                cached_model=best_payload.get("cached_model", response.model),
                reason=f"semantic_match:sim={best_score:.4f}",
            )

        return CacheLookupResult(
            status="MISS",
            similarity=round(best_score, 4) if best_score >= 0 else None,
            reason="below_similarity_threshold",
        )

    def _lookup_memory(
        self,
        tenant_id: str,
        model_version: str,
        sig: str,
        embedding: np.ndarray,
        allow_semantic: bool,
    ) -> CacheLookupResult:
        now = time.monotonic()
        ns = self._namespace(tenant_id, model_version)
        exact_key = f"{ns}::{sig}"
        entry = self._memory_exact.get(exact_key)
        if entry is not None:
            if entry.expires_at > now and entry.tenant_id == tenant_id:
                response = ChatCompletionResponse.model_validate_json(entry.response_json)
                return CacheLookupResult(
                    status="HIT",
                    match_type="exact",
                    similarity=1.0,
                    response=response,
                    cached_model=entry.cached_model,
                    reason="exact_match",
                )
            self._memory_exact.pop(exact_key, None)

        if not allow_semantic:
            return CacheLookupResult(status="MISS", reason="multi_turn_exact_miss")

        candidates = self._memory_vectors.get(ns, [])
        active: list[_MemoryCacheEntry] = []
        best_score = -1.0
        best_entry: _MemoryCacheEntry | None = None
        for item in candidates:
            if item.expires_at <= now:
                continue
            active.append(item)
            if item.tenant_id != tenant_id:
                continue
            score = cosine_similarity(embedding, item.embedding)
            if score > best_score:
                best_score = score
                best_entry = item
        self._memory_vectors[ns] = active

        if best_entry is not None and best_score >= self._threshold:
            response = ChatCompletionResponse.model_validate_json(best_entry.response_json)
            return CacheLookupResult(
                status="HIT",
                match_type="semantic",
                similarity=round(best_score, 4),
                response=response,
                cached_model=best_entry.cached_model,
                reason=f"semantic_match:sim={best_score:.4f}",
            )

        return CacheLookupResult(
            status="MISS",
            similarity=round(best_score, 4) if best_score >= 0 else None,
            reason="below_similarity_threshold",
        )

    async def store(
        self,
        tenant_id: str,
        request: ChatCompletionRequest,
        model_version: str,
        embedding: np.ndarray,
        response: ChatCompletionResponse,
        ttl_seconds: int | None = None,
        cache_control_header: str | None = None,
    ) -> bool:
        """Persist an eligible response under the tenant's isolated namespace."""
        if not self._enabled:
            return False

        eligibility = check_cache_eligibility(
            request=request,
            max_temperature=self._max_temp,
            cache_control_header=cache_control_header,
        )
        if not eligibility.eligible:
            return False

        ttl = ttl_seconds or self._ttl
        allow_semantic = len(request.messages) == 1
        sig = compute_context_signature(
            messages=request.messages,
            model_version=model_version,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
        )

        payload = {
            "tenant_id": tenant_id,
            "model_version": model_version,
            "cached_model": response.model,
            "response": response.model_dump(mode="json"),
        }

        if self._redis is not None:
            try:
                exact_key = self._exact_redis_key(tenant_id, model_version, sig)
                await self._redis.set(exact_key, json.dumps(payload), ex=ttl)
                if allow_semantic:
                    vec_key = self._vec_entry_redis_key(tenant_id, model_version, sig)
                    idx_key = self._vec_index_redis_key(tenant_id, model_version)
                    vec_payload = dict(payload)
                    vec_payload["embedding"] = [round(float(x), 6) for x in embedding.tolist()]
                    await self._redis.set(vec_key, json.dumps(vec_payload), ex=ttl)
                    await self._redis.lpush(idx_key, vec_key)
                    await self._redis.ltrim(idx_key, 0, self._max_semantic_scan - 1)
                    await self._redis.expire(idx_key, ttl)
                return True
            except Exception as exc:
                logger.warning("Redis cache store failed (%s)", exc.__class__.__name__)
                if self._fail_open:
                    return False
                raise

        ns = self._namespace(tenant_id, model_version)
        exact_key = f"{ns}::{sig}"
        entry = _MemoryCacheEntry(
            exact_key=exact_key,
            tenant_id=tenant_id,
            model_version=model_version,
            context_hash=sig,
            embedding=embedding.astype(np.float32, copy=True),
            response_json=response.model_dump_json(),
            cached_model=response.model,
            expires_at=time.monotonic() + ttl,
        )
        self._memory_exact[exact_key] = entry
        if allow_semantic:
            bucket = self._memory_vectors.setdefault(ns, [])
            bucket.insert(0, entry)
            del bucket[self._max_semantic_scan :]
        return True

    async def invalidate_tenant(self, tenant_id: str, model_version: str | None = None) -> int:
        """Remove cached entries for a tenant (optionally scoped to a model version)."""
        removed = 0
        if self._redis is None:
            for key in list(self._memory_exact):
                entry = self._memory_exact[key]
                if entry.tenant_id == tenant_id and (
                    model_version is None or entry.model_version == model_version
                ):
                    self._memory_exact.pop(key, None)
                    removed += 1
            for ns in list(self._memory_vectors):
                if ns.startswith(f"{tenant_id}::") and (
                    model_version is None or ns == self._namespace(tenant_id, model_version)
                ):
                    removed += len(self._memory_vectors.pop(ns, []))
            return removed

        pattern = f"{self._prefix}:cache:*:{tenant_id}:{model_version or '*'}:*"
        async for key in self._redis.scan_iter(match=pattern):
            await self._redis.delete(key)
            removed += 1
        return removed

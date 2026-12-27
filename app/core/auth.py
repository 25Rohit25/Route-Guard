"""API key hashing, tenant authentication, and separate admin key verification."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass


def hash_api_key(raw_key: str, pepper: str = "") -> str:
    """Return a deterministic SHA-256 hex digest for storing/looking up API keys.

    Raw API keys are never persisted or logged; only their keyed digest is stored.
    """
    return hmac.new(pepper.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Extract a Bearer token from an HTTP Authorization header."""
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


@dataclass(frozen=True)
class TenantContext:
    """Authenticated tenant identity derived strictly from the API key."""

    tenant_id: str
    key_id: str
    key_hash: str
    budget_policy: str = "reject"  # "reject" (HTTP 429) or "downgrade"
    daily_budget_usd: float = 10.0


class ApiKeyStore:
    """In-memory hash-indexed API key registry backed by DB rows when available."""

    def __init__(self, pepper: str = "") -> None:
        self._pepper = pepper
        self._by_hash: dict[str, TenantContext] = {}

    def register_raw_key(
        self,
        tenant_id: str,
        raw_key: str,
        key_id: str | None = None,
        budget_policy: str = "reject",
        daily_budget_usd: float = 10.0,
    ) -> str:
        """Register a raw key by computing and storing only its hash."""
        digest = hash_api_key(raw_key, self._pepper)
        derived_id = key_id or f"key_{digest[:12]}"
        self._by_hash[digest] = TenantContext(
            tenant_id=tenant_id,
            key_id=derived_id,
            key_hash=digest,
            budget_policy=budget_policy,
            daily_budget_usd=daily_budget_usd,
        )
        return digest

    def register_key_hash(self, ctx: TenantContext) -> None:
        """Register a pre-hashed tenant API key record (e.g. loaded from PostgreSQL)."""
        self._by_hash[ctx.key_hash] = ctx

    def authenticate(self, raw_key: str | None) -> TenantContext | None:
        """Resolve a raw Bearer API key to its TenantContext using constant-time compare."""
        if not raw_key:
            return None
        candidate_digest = hash_api_key(raw_key, self._pepper)
        matched: TenantContext | None = None
        for stored_hash, ctx in self._by_hash.items():
            if hmac.compare_digest(candidate_digest, stored_hash):
                matched = ctx
        return matched


def verify_admin_key(raw_key: str | None, expected_admin_key: str) -> bool:
    """Verify the separate admin API key in constant time."""
    if not raw_key or not expected_admin_key:
        return False
    return hmac.compare_digest(raw_key.encode("utf-8"), expected_admin_key.encode("utf-8"))

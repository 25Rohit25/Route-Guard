"""Unit tests for API key hashing, tenant auth, and separate admin key verification."""

from app.core.auth import (
    ApiKeyStore,
    extract_bearer_token,
    hash_api_key,
    verify_admin_key,
)


def test_hash_api_key_is_deterministic_and_non_plaintext() -> None:
    raw = "rg_live_secret_12345"
    digest_a = hash_api_key(raw, pepper="pep-1")
    digest_b = hash_api_key(raw, pepper="pep-1")
    digest_other = hash_api_key(raw, pepper="pep-2")

    assert digest_a == digest_b
    assert digest_a != raw
    assert digest_a != digest_other


def test_extract_bearer_token() -> None:
    assert extract_bearer_token("Bearer abc123") == "abc123"
    assert extract_bearer_token("bearer   xyz ") == "xyz"
    assert extract_bearer_token("Basic abc123") is None
    assert extract_bearer_token("") is None
    assert extract_bearer_token(None) is None


def test_api_key_store_authenticates_only_registered_keys() -> None:
    store = ApiKeyStore(pepper="test-pepper")
    stored_hash = store.register_raw_key("tenant-alpha", "rg_dev_alpha_key")
    assert stored_hash not in "rg_dev_alpha_key"

    ctx = store.authenticate("rg_dev_alpha_key")
    assert ctx is not None
    assert ctx.tenant_id == "tenant-alpha"
    assert store.authenticate("rg_dev_wrong_key") is None
    assert store.authenticate(None) is None


def test_admin_key_verification_is_separate() -> None:
    assert verify_admin_key("rg_admin_secret", "rg_admin_secret") is True
    assert verify_admin_key("rg_dev_tenant_key", "rg_admin_secret") is False
    assert verify_admin_key(None, "rg_admin_secret") is False

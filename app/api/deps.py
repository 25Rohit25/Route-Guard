"""FastAPI dependencies for tenant auth, separate admin auth, and shared app state."""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from app.core.auth import TenantContext, extract_bearer_token, verify_admin_key


async def require_tenant(
    request: Request,
    authorization: str | None = Header(default=None),
) -> TenantContext:
    """Authenticate a tenant solely from its Bearer API key (never from request body)."""
    token = extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Bearer API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    api_key_store = request.app.state.api_key_store
    tenant = api_key_store.authenticate(token)
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return tenant


async def require_admin(
    request: Request,
    authorization: str | None = Header(default=None),
    x_admin_key: str | None = Header(default=None),
) -> None:
    """Protect admin endpoints separately from tenant inference API keys."""
    candidate = x_admin_key or extract_bearer_token(authorization)
    expected = request.app.state.settings.admin_api_key
    if not verify_admin_key(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin authentication required",
        )

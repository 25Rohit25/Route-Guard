"""Structured JSON logging with API-key and secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.I),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{10,})\b"),
    re.compile(r"\b(rg_(?:live|dev|admin)_[A-Za-z0-9_\-]{6,})\b"),
)


def redact_secrets(text: str) -> str:
    """Replace credential-like substrings before writing log lines."""
    redacted = text
    redacted = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[1].sub("[REDACTED_KEY]", redacted)
    redacted = _SECRET_PATTERNS[2].sub("[REDACTED_RG_KEY]", redacted)
    return redacted


class JsonFormatter(logging.Formatter):
    """Compact single-line JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_secrets(record.getMessage()),
        }
        for key in ("request_id", "tenant_id", "model", "cache_status", "route_name", "status_code"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, separators=(",", ":"))


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)

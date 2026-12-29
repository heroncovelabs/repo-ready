"""Redact bearer tokens, API keys and credentials from structured JSON log records.

``redact_text(text)`` rewrites a single string. It masks ``Bearer`` tokens,
well-known API key shapes (``sk-...``, ``ghp_...``), ``key=value`` style
assignments for token, secret, password and API key names, credentials in URL
userinfo, and email addresses.

``redact_record(record)`` applies the same rules to a JSON-like mapping, walking
nested mappings and lists. Values stored under secret-named keys (``password``,
``api_key``, ``authorization``, ...) are masked whole. The result has its keys
sorted so the output is deterministic.

``redact_json_line(line)`` parses one JSON log line, redacts it and serialises it
back with sorted keys and compact separators.

Malformed input raises ``LogRedactError`` (a ``ValueError``). Wrong argument
types raise ``TypeError``. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its string value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

# (pattern, replacement) pairs applied in order. Bearer runs first so its token is masked before the
# generic assignment rule, and URL userinfo runs before the email rule so it is masked as a credential.
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\1 " + REDACTED),
    (re.compile(r"\b(?:sk-|gh[pousr]_)[A-Za-z0-9_-]{16,}"), REDACTED),
    (
        re.compile(
            r"(?<![A-Za-z])"
            r"((?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|pwd)"
            r"\s*[=:]\s*[\"']?)"
            r"[^\s\"',;&]+",
            re.IGNORECASE,
        ),
        r"\1" + REDACTED,
    ),
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE), r"\1" + REDACTED + "@"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), REDACTED),
)


class LogRedactError(ValueError):
    """Raised when a log record or line is malformed and cannot be redacted."""


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, credentials and emails masked."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    for pattern, replacement in _TEXT_RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_record(record: Mapping[str, object]) -> dict[str, object]:
    """Return a redacted copy of ``record`` with its keys in sorted order."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    return _redact_mapping(record, 0)


def redact_json_line(line: str) -> str:
    """Parse one JSON object log line, redact it, and return it as compact JSON with sorted keys."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    return json.dumps(_redact_mapping(parsed, 0), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_mapping(mapping: Mapping[object, object], depth: int) -> dict[str, object]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    for key in mapping:
        if not isinstance(key, str):
            raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
    return {key: _redact_value(mapping[key], key, depth + 1) for key in sorted(mapping)}


def _redact_value(value: object, key: str | None, depth: int) -> object:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, None, depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record values must be finite numbers")
        return value
    if isinstance(value, str):
        if key is not None and value and _is_secret_key(key):
            return REDACTED
        return redact_text(value)
    raise LogRedactError(f"unsupported record value type: {type(value).__name__}")

"""Redact credentials from structured JSON log records.

Public API:

- ``redact_text(text)`` scrubs a free-form string: ``Bearer`` tokens, API key
  assignments (``api_key=...``, ``token: ...``), well-known token shapes (AWS
  access key ids, GitHub tokens, ``sk-`` keys), passwords embedded in URLs and
  email addresses.
- ``redact_record(record)`` walks a JSON-like mapping. Values under
  credential-looking keys (``password``, ``api_key``, ``authorization``, ...) are
  replaced wholesale, and every string value goes through ``redact_text``.
  Keys are emitted in sorted order so the output is deterministic.
- ``redact_json_line(line)`` parses one JSON object line, redacts it and returns
  canonical JSON (sorted keys, compact separators).

Malformed input raises ``TypeError`` (wrong Python type) or ``ValueError``
(bad JSON, non-object line, non-finite number, excessive nesting). Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["MAX_DEPTH", "REDACTED", "RedactionResult", "redact_json_line", "redact_record", "redact_text"]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a value as secret.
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

_BEARER = re.compile(r"(?<![A-Za-z0-9])(Bearer)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(api[_-]?key|x-api-key|access[_-]?token|client[_-]?secret|secret|password|passwd|token)"
    r"(?![A-Za-z0-9])"
    r"(\"?'?\s*[=:]\s*[\"']?)"
    r"(?!\[REDACTED\])[^\s\"',;&]+",
    re.IGNORECASE,
)
_TOKEN_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
)
_URL_CREDENTIALS = re.compile(
    r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<user>[^\s/:@]+):(?P<password>[^\s/@]+)@",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactionResult:
    """Redacted record plus the number of values that were replaced."""

    record: dict[str, Any]
    redactions: int


def _scrub_text(text: str) -> tuple[str, int]:
    count = 0

    def sub(pattern: re.Pattern[str], repl: Any, value: str) -> str:
        nonlocal count
        value, n = pattern.subn(repl, value)
        count += n
        return value

    text = sub(_BEARER, lambda m: f"{m.group(1)} {REDACTED}", text)
    text = sub(_KEY_VALUE, lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    for shape in _TOKEN_SHAPES:
        text = sub(shape, REDACTED, text)
    text = sub(_URL_CREDENTIALS, lambda m: f"{m.group('scheme')}{m.group('user')}:{REDACTED}@", text)
    text = sub(_EMAIL, REDACTED, text)
    return text, count


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _scrub_value(value: Any, depth: int) -> tuple[Any, int]:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    if value is None or isinstance(value, bool | int):
        return value, 0
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float values are not valid JSON")
        return value, 0
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, Mapping):
        return _scrub_mapping(value, depth)
    if isinstance(value, list | tuple):
        items: list[Any] = []
        total = 0
        for item in value:
            scrubbed, n = _scrub_value(item, depth + 1)
            items.append(scrubbed)
            total += n
        return items, total
    raise TypeError(f"unsupported value type in log record: {type(value).__name__}")


def _scrub_mapping(mapping: Mapping[Any, Any], depth: int) -> tuple[dict[str, Any], int]:
    for key in mapping:
        if not isinstance(key, str):
            raise TypeError(f"log record keys must be str, got {type(key).__name__}")
    out: dict[str, Any] = {}
    total = 0
    for key in sorted(mapping):
        value = mapping[key]
        if value is not None and _is_secret_key(key):
            out[key] = REDACTED
            total += 1
            continue
        out[key], n = _scrub_value(value, depth + 1)
        total += n
    return out, total


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, URL passwords and emails replaced."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return _scrub_text(text)[0]


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-like mapping, returning a new dict with sorted keys."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    scrubbed, count = _scrub_mapping(record, 0)
    return RedactionResult(record=scrubbed, redactions=count)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite constant {name} is not valid JSON")


def redact_json_line(line: str) -> str:
    """Redact one JSON object log line and return it as canonical JSON."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, got {type(line).__name__}")
    if not line.strip():
        raise ValueError("log line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"log line is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"log line must be a JSON object, got {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

"""Redact credentials from structured JSON log records.

``redact_text(text)`` rewrites bearer tokens, well-known API key shapes,
credentials embedded in URLs, ``password=``/``api_key:``-style assignments and
email addresses inside a string. ``redact_record(record)`` applies the same
rules to every string in a JSON-compatible mapping and also replaces the value
of any secret-named key (``password``, ``apiKey``, ``clientSecret``, ...) with
``REDACTED``. ``redact_json_line(line)`` does the same for one JSON object
serialised as a line.

Inputs are validated strictly: wrong types raise ``TypeError``; malformed JSON,
non-object JSON and over-deep nesting raise ``ValueError``. Output key order is
deterministic (sorted for JSON lines, input order for records). Only the Python
standard library is used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
_SECRET_NAME_FRAGMENTS = (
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

# Ordered (pattern, replacement) rules applied to every string.
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+=*"), f"Bearer {REDACTED}"),
    (re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{8,}"), REDACTED),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), REDACTED),
    (re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@"), r"\1" + REDACTED + "@"),
    (
        re.compile(
            r"(?i)\b((?:api[_-]?key|x-api-key|access[_-]?key|password|passwd|secret|token)"
            r"[\"']?\s*[=:]\s*[\"']?)[^\s\"',;&]+"
        ),
        r"\1" + REDACTED,
    ),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), REDACTED),
)


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record together with the number of values that were rewritten."""

    record: dict[str, Any]
    redaction_count: int


def _require_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")


def _redact_string(text: str) -> tuple[str, int]:
    total = 0
    for pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total


def _is_secret_name(name: str) -> bool:
    compact = "".join(ch for ch in name.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def _walk(value: Any, depth: int) -> tuple[Any, int]:
    if depth > MAX_DEPTH:
        raise ValueError(f"log record nesting exceeds {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        total = 0
        for item in value:
            new_item, count = _walk(item, depth + 1)
            items.append(new_item)
            total += count
        return items, total
    if isinstance(value, Mapping):
        return _walk_mapping(value, depth + 1)
    raise TypeError(f"unsupported value type in log record: {type(value).__name__}")


def _walk_mapping(mapping: Mapping[Any, Any], depth: int) -> tuple[dict[str, Any], int]:
    out: dict[str, Any] = {}
    total = 0
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"log record keys must be str, got {type(key).__name__}")
        is_container = isinstance(value, (list, tuple, Mapping))
        if _is_secret_name(key) and value is not None and not is_container:
            out[key] = REDACTED
            total += 1
            continue
        new_value, count = _walk(value, depth)
        out[key] = new_value
        total += count
    return out, total


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, URL credentials and emails masked."""
    _require_str(text, "text")
    return _redact_string(text)[0]


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-compatible log record without mutating the input.

    Secret-named keys with scalar values are replaced by ``REDACTED``; every
    string value is passed through ``redact_text``. Raises ``TypeError`` for a
    non-mapping record, non-str keys or unsupported value types, and
    ``ValueError`` when nesting exceeds ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    out, total = _walk_mapping(record, 1)
    return RedactionResult(record=out, redaction_count=total)


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return it as compact JSON with sorted keys.

    Raises ``TypeError`` for a non-str line, and ``ValueError`` for empty or
    malformed JSON or for JSON that is not an object.
    """
    _require_str(line, "line")
    if not line.strip():
        raise ValueError("log line must not be empty")
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON log line: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"log line must be a JSON object, got {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

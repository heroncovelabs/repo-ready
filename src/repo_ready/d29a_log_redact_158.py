"""Deterministically redact secrets from structured JSON log records.

Public API (standard library only, fully deterministic):

- ``redact_text(text)`` redacts bearer and basic authorization values, known
  token shapes (AWS access key ids, GitHub, Slack and ``sk-`` style keys),
  ``key=value`` / ``key: value`` credentials for secret-like names, credentials
  embedded in URLs, and email addresses inside one string.
- ``redact_record(record)`` validates a JSON-compatible mapping and returns a
  ``RedactionResult`` holding a new record with sorted keys. Values under
  secret-named keys (``password``, ``authorization``, ``api_key``, ...) are
  replaced wholesale; every other string is passed through ``redact_text``.
- ``redact_json_line(line)`` parses one JSON object line and returns the
  redacted record serialised with sorted keys and compact separators.

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for
wrong values (non-finite floats, oversized integers, excessive nesting,
malformed JSON, non-object JSON lines).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "MAX_DEPTH",
    "MAX_INT_BITS",
    "REDACTED",
    "REDACTED_EMAIL",
    "JSONValue",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32
MAX_INT_BITS = 64

JSONValue = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]

# Order matters: more specific shapes run before the generic key=value rule.
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bBearer[ \t]+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), f"Bearer {REDACTED}"),
    (
        re.compile(r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{8,}|xox[abprs]-[A-Za-z0-9-]{8,}|sk-[A-Za-z0-9_-]{8,})\b"),
        REDACTED,
    ),
    (
        re.compile(r"(\b\w+://)[^\s/:@]+:[^\s/@]+@"),
        rf"\1{REDACTED}@",
    ),
    (
        re.compile(
            r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
            r"secret|password|passwd|token)\b[\"']?[ \t]*[=:][ \t]*[\"']?)[^\s\"',;&}]+"
        ),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED_EMAIL,
    ),
)

_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "proxyauthorization",
        "password",
        "passwd",
        "secret",
        "clientsecret",
        "token",
        "accesstoken",
        "authtoken",
        "apikey",
        "xapikey",
        "privatekey",
    }
)


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the number of values that were changed."""

    record: dict[str, JSONValue] = field(default_factory=dict)
    redaction_count: int = 0


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def _redact_text(text: str) -> tuple[str, int]:
    total = 0
    for pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total


def redact_text(text: str) -> str:
    """Return ``text`` with secrets and email addresses replaced."""
    return _redact_text(_check_text(text, "text"))[0]


def _normalise_key(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _check_scalar(value: object, path: str) -> JSONValue:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        if value.bit_length() > MAX_INT_BITS:
            raise ValueError(f"{path}: integer exceeds {MAX_INT_BITS} bits")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path}: float must be finite")
        return value
    raise TypeError(f"{path}: unsupported value type {type(value).__name__}")


def _redact_value(value: object, path: str, depth: int) -> tuple[JSONValue, int]:
    if depth > MAX_DEPTH:
        raise ValueError(f"{path}: nesting deeper than {MAX_DEPTH}")
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1)
    if isinstance(value, (list, tuple)):
        items: list[JSONValue] = []
        total = 0
        for index, item in enumerate(value):
            redacted, count = _redact_value(item, f"{path}[{index}]", depth + 1)
            items.append(redacted)
            total += count
        return items, total
    scalar = _check_scalar(value, path)
    if isinstance(scalar, str):
        return _redact_text(scalar)
    return scalar, 0


def _redact_mapping(
    record: Mapping[object, object], path: str, depth: int
) -> tuple[dict[str, JSONValue], int]:
    out: dict[str, JSONValue] = {}
    total = 0
    keys: list[str] = []
    for raw_key in record:
        if not isinstance(raw_key, str):
            raise TypeError(f"{path}: keys must be str, got {type(raw_key).__name__}")
        keys.append(raw_key)
    for key in sorted(keys):
        child_path = f"{path}.{key}" if path else key
        raw = record[key]
        if _normalise_key(key) in _SENSITIVE_KEYS and raw is not None:
            if isinstance(raw, (Mapping, list, tuple)):
                # Validate the subtree so malformed input still fails loudly.
                _, count = _redact_value(raw, child_path, depth)
            else:
                _check_scalar(raw, child_path)
                count = 0
            out[key] = REDACTED
            total += count + 1
            continue
        value, count = _redact_value(raw, child_path, depth)
        out[key] = value
        total += count
    return out, total


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Validate and redact one structured log record.

    The input is not modified. Keys in the result are sorted.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    out, count = _redact_mapping(record, "", 0)
    return RedactionResult(record=out, redaction_count=count)


def redact_json_line(line: str) -> str:
    """Parse one JSON object line, redact it, and re-serialise it deterministically."""
    text = _check_text(line, "line")
    try:
        parsed = json.loads(text)
    except RecursionError as exc:
        raise ValueError("line: nesting too deep") from exc
    if not isinstance(parsed, dict):
        raise ValueError("line must contain a JSON object")
    result = redact_record(parsed)
    return json.dumps(
        result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )

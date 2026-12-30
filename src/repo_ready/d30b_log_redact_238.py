"""Redact secrets from structured JSON log records (variant d30b-238).

Public API:

- ``redact_text(text)`` replaces bearer tokens, API-key shaped tokens,
  ``key=value`` / ``key: value`` credentials, URL user:password pairs and
  email addresses inside a string;
- ``redact_record(record)`` walks a JSON-like mapping, replaces the value of
  every secret-named key (``password``, ``token``, ``api_key``, ``secret``,
  ``authorization``, ...) and applies ``redact_text`` to every other string;
- ``redact_json_line(line)`` parses one JSON log line, redacts it and returns
  canonical JSON (sorted keys, compact separators) so output is deterministic.

Invalid input raises ``TypeError`` (wrong Python type) or ``LogRedactError``
(malformed JSON, non-object records, unsupported values, excessive nesting).
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactedRecord",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final = "[REDACTED]"
MAX_DEPTH: Final = 32

_SECRET_KEY_FRAGMENTS: Final = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_BEARER = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+")
_URL_CREDENTIALS = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?i)((?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|secret|password|passwd|token)"
    r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',;&}]+"
)
_API_KEY_SHAPE = re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9][A-Za-z0-9_-]{15,}\b")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or line is malformed or unsupported."""


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted record plus the number of values that were changed."""

    data: dict[str, object] = field(default_factory=dict)
    redactions: int = 0


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, credentials and emails masked."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    out = _BEARER.sub(lambda m: m.group(1) + REDACTED, text)
    out = _URL_CREDENTIALS.sub(lambda m: m.group(1) + REDACTED + "@", out)
    out = _KEY_VALUE.sub(lambda m: m.group(1) + REDACTED, out)
    out = _API_KEY_SHAPE.sub(REDACTED, out)
    return _EMAIL.sub(REDACTED, out)


def redact_record(record: Mapping[str, object]) -> RedactedRecord:
    """Return a redacted copy of a JSON-like mapping with string keys."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counter = [0]
    data = _redact_mapping(record, 0, counter)
    return RedactedRecord(data=data, redactions=counter[0])


def redact_json_line(line: str) -> str:
    """Parse one JSON object log line, redact it and return canonical JSON."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("log line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON log line: {exc.msg} at column {exc.colno}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    redacted = redact_record(parsed).data
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not allowed in log records")


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_mapping(record: Mapping[object, object], depth: int, counter: list[int]) -> dict[str, object]:
    _check_depth(depth)
    result: dict[str, object] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise LogRedactError(f"record keys must be strings, not {type(key).__name__}")
        if _is_secret_key(key) and value is not None:
            result[key] = REDACTED
            counter[0] += 1
        else:
            result[key] = _redact_value(value, depth + 1, counter)
    return result


def _redact_value(value: object, depth: int, counter: list[int]) -> object:
    if value is None or isinstance(value, (bool, int, float)):
        if isinstance(value, float) and value != value:
            raise LogRedactError("NaN is not allowed in log records")
        return value
    if isinstance(value, str):
        redacted = redact_text(value)
        if redacted != value:
            counter[0] += 1
        return redacted
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth, counter)
    if isinstance(value, (list, tuple)):
        _check_depth(depth)
        return [_redact_value(item, depth + 1, counter) for item in value]
    raise LogRedactError(f"unsupported value type in log record: {type(value).__name__}")


def _check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"log record nested deeper than {MAX_DEPTH} levels")

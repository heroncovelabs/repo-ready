"""Redact bearer tokens, API keys and email/credential patterns from JSON log records.

Variant ``d29a-068`` of the ``log_redact`` utility.  The public API is:

- :func:`redact_text` redacts secrets inside a single string;
- :func:`redact_record` redacts a structured record (a mapping whose values may
  be nested mappings, sequences and JSON scalars) and returns a
  :class:`RedactedRecord` with the redacted data and the number of redactions;
- :func:`redact_json_line` redacts one JSON object encoded as text and returns
  canonical JSON (sorted keys, compact separators);
- :func:`redact_json_lines` applies :func:`redact_json_line` to a sequence of
  lines, preserving their order.

What is redacted:

- values of secret-named keys (``password``, ``api_key``, ``X-API-Key``,
  ``client_secret``, ``access_token``, ``authorization``, ...) are replaced by
  :data:`REDACTED` unless they are ``None``;
- ``Bearer <token>`` credentials in strings keep the scheme and lose the token;
- ``key=value`` / ``key: value`` assignments whose key is secret-named lose the
  value (including inside free text such as a log message);
- credentials embedded in URLs (``scheme://user:password@host``) lose the
  password;
- email addresses are replaced by :data:`REDACTED_EMAIL`.

Inputs are validated strictly: records must have string keys and only JSON-like
values (``str``, ``int``, finite ``float``, ``bool``, ``None``, nested mappings
and lists/tuples).  Anything else raises :class:`TypeError` (wrong type) or
:class:`ValueError` (right type, unacceptable value such as NaN or excessive
nesting).  Only the Python standard library is used and results are
deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "RedactedRecord",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"

# Maximum nesting depth of a record; deeper (or cyclic) structures are rejected.
MAX_DEPTH = 64

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a key as secret.
_SECRET_KEY_FRAGMENTS = (
    "apikey",
    "accesskey",
    "accesstoken",
    "authorization",
    "authtoken",
    "clientsecret",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "sessiontoken",
    "token",
)

_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+")
_URL_CREDENTIALS = re.compile(r"\b([a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])"
    r"((?:x-)?(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret|password|passwd|token)"
    r"[\"']?\s*[:=]\s*[\"']?)"
    r"([^\s\"',;&]+)"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted record and how many values were changed while redacting it."""

    data: dict[str, Any]
    redaction_count: int = 0


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, credentials, secret assignments and emails redacted."""
    _check_text(text, "text")
    out, _ = _redact_text(text)
    return out


def _redact_text(text: str) -> tuple[str, int]:
    count = 0
    steps = (
        (_URL_CREDENTIALS, lambda m: f"{m.group(1)}{m.group(2)}:{REDACTED}@"),
        (_BEARER, lambda m: f"{m.group(1)} {REDACTED}"),
        (_ASSIGNMENT, lambda m: f"{m.group(1)}{REDACTED}"),
        (_EMAIL, lambda m: REDACTED_EMAIL),
    )
    for pattern, repl in steps:
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: object, key: str | None, depth: int, counter: list[int]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    if value is None:
        return None
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1, counter)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, None, depth + 1, counter) for item in value]
    if isinstance(value, bool) or isinstance(value, int):
        if key is not None and _is_secret_key(key):
            counter[0] += 1
            return REDACTED
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("record values must be finite floats")
        if key is not None and _is_secret_key(key):
            counter[0] += 1
            return REDACTED
        return value
    if isinstance(value, str):
        if key is not None and _is_secret_key(key):
            counter[0] += 1
            return REDACTED
        redacted, n = _redact_text(value)
        counter[0] += n
        return redacted
    raise TypeError(f"unsupported record value type: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], depth: int, counter: list[int]) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    out: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}")
        out[key] = _redact_value(value, key, depth, counter)
    return out


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Return a redacted copy of ``record`` together with the number of redactions.

    The input is never modified.  Keys are kept as given; the output mapping
    preserves the input's key order.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    counter = [0]
    data = _redact_mapping(record, 1, counter)
    return RedactedRecord(data=data, redaction_count=counter[0])


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {name}")


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text and return it as canonical JSON.

    The output has sorted keys and compact separators so it is deterministic.
    Malformed JSON, non-object JSON and non-finite numbers raise
    :class:`ValueError`.
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON log line: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"JSON log line must be an object, not {type(parsed).__name__}")
    redacted = redact_record(parsed).data
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_json_lines(lines: Iterable[str]) -> list[str]:
    """Apply :func:`redact_json_line` to each line, preserving order.

    ``lines`` must be an iterable of strings (a single string is rejected rather
    than being iterated character by character).  Any invalid line raises the
    error for that line, with its 1-based position in the message.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not " + type(lines).__name__)
    out: list[str] = []
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be str, not {type(line).__name__}")
        try:
            out.append(redact_json_line(line))
        except ValueError as exc:
            raise ValueError(f"line {index}: {exc}") from exc
    return out

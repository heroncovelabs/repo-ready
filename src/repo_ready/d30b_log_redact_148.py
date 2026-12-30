"""Deterministic redaction of secrets in structured JSON log records (variant d30b-148).

Public API:

- ``redact_text(text)`` replaces bearer tokens, well-known API key shapes,
  credentials embedded in URLs, ``key=value`` / ``"key": "value"`` secrets and
  email addresses in a string. It returns a ``RedactionResult``.
- ``redact_record(record)`` returns a new plain ``dict`` with every string value
  redacted. Fields whose names look like secrets (``password``, ``api_key``,
  ``token``, ``authorization``, ...) have their whole value replaced.
  Nested mappings, lists and tuples are processed recursively; keys are
  emitted in sorted order.
- ``redact_json_line(line)`` / ``redact_json_lines(lines)`` do the same for
  JSON-encoded log lines and return canonical JSON text (sorted keys, compact
  separators).

Invalid types raise ``TypeError``. Malformed or out-of-range values (bad JSON,
non-object top-level records, non-finite floats, nesting deeper than
``MAX_DEPTH``) raise ``LogRedactError``, a ``ValueError`` subclass. Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32


class LogRedactError(ValueError):
    """Raised for malformed log records or values outside the supported domain."""


@dataclass(frozen=True)
class RedactionResult:
    """Output of ``redact_text``: the redacted text and the number of replacements made."""

    text: str
    replacements: int


# URL credentials: scheme://user:secret@host -> scheme://user:[REDACTED]@host
_URL_CREDENTIALS = re.compile(r"(?P<head>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+@", re.IGNORECASE)
# Bearer tokens: "Bearer abc.def" -> "Bearer [REDACTED]"
_BEARER = re.compile(r"(?P<head>\bbearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
# Well-known credential shapes that are secret wherever they appear.
_TOKEN_SHAPES = re.compile(
    r"\b(?:sk|pk|rk)[-_][A-Za-z0-9]{16,}\b"  # sk-..., pk_..., rk_...
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"  # GitHub tokens
    r"|\bAKIA[0-9A-Z]{16}\b"  # AWS access key ids
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}\b"  # Slack tokens
)
# Secret-named key=value or "key": "value" pairs.
_KEY_VALUE = re.compile(
    r"(?P<head>(?<![A-Za-z0-9])(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token"
    r"|client[_-]?secret|secret|password|passwd)[\"']?\s*[:=]\s*[\"']?)"
    r"[^\s\"',;&]+",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# Applied in this order; each entry is (pattern, replacement template).
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_URL_CREDENTIALS, r"\g<head>" + REDACTED + "@"),
    (_BEARER, r"\g<head>" + REDACTED),
    (_TOKEN_SHAPES, REDACTED),
    (_KEY_VALUE, r"\g<head>" + REDACTED),
    (_EMAIL, REDACTED),
)

# Compacted (lower-case, alphanumeric-only) key names whose whole value is secret.
_SECRET_KEY_SUFFIXES = (
    "apikey",
    "accesstoken",
    "authtoken",
    "authorization",
    "clientsecret",
    "password",
    "passwd",
    "privatekey",
    "secret",
    "secretkey",
    "token",
)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> RedactionResult:
    """Redact secrets in ``text`` and report how many replacements were made."""
    result = _check_text(text, "text")
    total = 0
    for pattern, replacement in _TEXT_RULES:
        result, count = pattern.subn(replacement, result)
        total += count
    return RedactionResult(text=result, replacements=total)


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(compact.endswith(suffix) for suffix in _SECRET_KEY_SUFFIXES)


def _redact_value(value: object, depth: int) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite float values are not allowed in log records")
        return value
    if isinstance(value, str):
        return redact_text(value).text
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1)
    if isinstance(value, list | tuple):
        return [_redact_value(item, depth + 1) for item in value]
    raise TypeError(f"unsupported value type in log record: {type(value).__name__}")


def _redact_mapping(record: Mapping[Any, Any], depth: int) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"log record keys must be str, not {type(key).__name__}")
    out: dict[str, Any] = {}
    for key in sorted(record):
        value = record[key]
        if value is not None and _is_secret_key(key):
            out[key] = REDACTED
        else:
            out[key] = _redact_value(value, depth)
    return out


def redact_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a redacted copy of a structured log record with keys in sorted order."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    return _redact_mapping(record, 0)


def redact_json_line(line: str) -> str:
    """Redact one JSON-encoded log record and return canonical JSON text."""
    text = _check_text(line, "line")
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must hold a JSON object, not {type(parsed).__name__}")
    redacted = _redact_mapping(parsed, 0)
    try:
        return json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"log record cannot be encoded as JSON: {exc}") from exc


def redact_json_lines(lines: Sequence[str]) -> list[str]:
    """Redact a sequence of JSON log lines, reporting the failing index on malformed input."""
    if isinstance(lines, str | bytes) or not isinstance(lines, Sequence):
        raise TypeError(f"lines must be a sequence of str, not {type(lines).__name__}")
    out: list[str] = []
    for index, line in enumerate(lines):
        try:
            out.append(redact_json_line(line))
        except LogRedactError as exc:
            raise LogRedactError(f"line {index}: {exc}") from exc
    return out

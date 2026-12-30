"""Deterministic redaction of secrets and personal data in structured JSON logs.

Public API:

- ``redact_string(text)`` redacts bearer tokens, well-known API key shapes,
  key/value credential assignments, credentials embedded in URLs and email
  addresses inside one string. Returns ``(redacted_text, RedactionStats)``.
- ``redact_record(record)`` applies ``redact_string`` to every string value of
  a JSON object, recursively, and replaces the value of any secret-named key
  (``password``, ``api_key``, ``authorization``, ...) with ``REDACTED``.
  Returns a ``RedactedRecord``.
- ``redact_json_lines(lines)`` parses each line as a JSON object, redacts it and
  serialises it back with sorted keys. Returns ``(lines, RedactionStats)``.

Invalid argument types raise ``TypeError``. Malformed log content (non-JSON
lines, non-object records, non-finite numbers, unsupported values, nesting
deeper than ``MAX_DEPTH``) raises ``LogRedactError``, a ``ValueError``.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "LogRedactError",
    "RedactedRecord",
    "RedactionStats",
    "redact_json_lines",
    "redact_record",
    "redact_string",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a field as secret.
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

_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+(?::[^\s/@]*)?@")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]{8,}=*")
_KNOWN_TOKENS = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})"
)
_ASSIGNMENT = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret|passwd|password|token)"
    r"\s*[=:]\s*)([\"']?)([^\s\"',;&\[\]]+)\2"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactionStats:
    """Counts of redactions made, per category."""

    bearer_tokens: int = 0
    api_keys: int = 0
    credentials: int = 0
    emails: int = 0
    sensitive_fields: int = 0

    @property
    def total(self) -> int:
        return self.bearer_tokens + self.api_keys + self.credentials + self.emails + self.sensitive_fields

    def __add__(self, other: object) -> RedactionStats:
        if not isinstance(other, RedactionStats):
            return NotImplemented
        return RedactionStats(
            bearer_tokens=self.bearer_tokens + other.bearer_tokens,
            api_keys=self.api_keys + other.api_keys,
            credentials=self.credentials + other.credentials,
            emails=self.emails + other.emails,
            sensitive_fields=self.sensitive_fields + other.sensitive_fields,
        )


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted JSON object together with the redactions made to produce it."""

    record: dict[str, Any] = field(default_factory=dict)
    stats: RedactionStats = field(default_factory=RedactionStats)


class LogRedactError(ValueError):
    """Raised when log content is malformed or holds an unsupported value."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_string(text: str) -> tuple[str, RedactionStats]:
    """Redact secrets and emails in ``text``; return the new text and the counts."""
    text = _require_str(text, "text")
    counts = {"bearer": 0, "key": 0, "cred": 0, "email": 0}

    def _count(name: str, pattern: re.Pattern[str], repl: Any) -> None:
        nonlocal text
        text, n = pattern.subn(repl, text)
        counts[name] += n

    _count("cred", _URL_CREDENTIALS, lambda m: m.group(1) + REDACTED + "@")
    _count("bearer", _BEARER, lambda m: m.group(1) + " " + REDACTED)
    _count("key", _KNOWN_TOKENS, REDACTED)
    _count("cred", _ASSIGNMENT, lambda m: m.group(1) + m.group(2) + REDACTED + m.group(2))
    _count("email", _EMAIL, REDACTED_EMAIL)

    stats = RedactionStats(
        bearer_tokens=counts["bearer"],
        api_keys=counts["key"],
        credentials=counts["cred"],
        emails=counts["email"],
    )
    return text, stats


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: object, depth: int, counts: dict[str, int]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise LogRedactError("non-finite float is not a valid JSON log value")
        return value
    if isinstance(value, str):
        redacted, stats = redact_string(value)
        counts["bearer_tokens"] += stats.bearer_tokens
        counts["api_keys"] += stats.api_keys
        counts["credentials"] += stats.credentials
        counts["emails"] += stats.emails
        return redacted
    if isinstance(value, list):
        return [_redact_value(item, depth + 1, counts) for item in value]
    if isinstance(value, dict):
        return _redact_mapping(value, depth + 1, counts)
    raise LogRedactError(f"unsupported value type in record: {type(value).__name__}")


def _redact_mapping(record: Mapping[Any, Any], depth: int, counts: dict[str, int]) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    out: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
        if _is_secret_key(key):
            out[key] = REDACTED
            counts["sensitive_fields"] += 1
        else:
            out[key] = _redact_value(value, depth, counts)
    return out


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Redact a structured JSON log record (a mapping with string keys)."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counts = {"bearer_tokens": 0, "api_keys": 0, "credentials": 0, "emails": 0, "sensitive_fields": 0}
    redacted = _redact_mapping(record, 1, counts)
    return RedactedRecord(record=redacted, stats=RedactionStats(**counts))


def redact_json_lines(lines: Iterable[str]) -> tuple[list[str], RedactionStats]:
    """Redact each JSON-object line; return canonical JSON lines and total stats."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not " + type(lines).__name__)
    out: list[str] = []
    total = RedactionStats()
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {number} must be str, not {type(line).__name__}")
        try:
            parsed = json.loads(line, parse_constant=_reject_constant)
        except LogRedactError:
            raise
        except json.JSONDecodeError as exc:
            raise LogRedactError(f"line {number} is not valid JSON: {exc.msg}") from None
        except (ValueError, RecursionError) as exc:
            raise LogRedactError(f"line {number} cannot be parsed: {type(exc).__name__}") from None
        if not isinstance(parsed, dict):
            raise LogRedactError(f"line {number} must be a JSON object")
        result = redact_record(parsed)
        total = total + result.stats
        out.append(json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return out, total


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite constant {name} is not valid in log JSON")

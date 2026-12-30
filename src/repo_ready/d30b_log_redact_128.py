"""Redact bearer tokens, API keys and credential patterns from structured logs.

Public API:

- ``redact_text(text)`` rewrites one string and returns the redacted string.
- ``redact_record(record)`` walks a JSON-like mapping (nested mappings, lists
  and tuples of ``str``/``int``/``float``/``bool``/``None``) and returns a
  ``RedactedRecord`` with the redacted data and per-rule counts.
- ``redact_json_line(line)`` parses one JSON object log line, redacts it and
  returns canonical JSON (sorted keys, compact separators).

Rules, applied in this fixed order to every string value:

``bearer``       ``Bearer <token>`` authorization values;
``url_userinfo`` ``scheme://user:password@host`` credentials;
``assignment``   ``password=...``, ``api_key: ...``, ``token=...`` and similar;
``token_shape``  well-known key shapes (``sk-``, ``AKIA``, ``ghp_``, ``xox*-``);
``email``        email addresses.

Mapping keys whose names look like secrets (``password``, ``api_key``,
``authorization``, ...) have their whole value replaced, whatever its type.

Invalid input raises ``TypeError`` (wrong Python type) or ``LogRedactError``
(right type, unusable content). Only the standard library is used and output
is deterministic.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "RedactionCount",
    "RedactedRecord",
    "LogRedactError",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}")
_URL_USERINFO_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@")
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_-]*?(?:password|passwd|secret|api[_-]?key|access[_-]?key|token)\b)"
    r"([\"']?\s*[:=]\s*)"
    r"(\"[^\"\n]*\"|'[^'\n]*'|[^\s,;&\"']+)"
)
_TOKEN_SHAPE_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,})"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

_SECRET_KEY_NAMES = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "apikey",
        "accesskey",
        "secretkey",
        "authorization",
        "credential",
        "credentials",
        "privatekey",
    }
)


class LogRedactError(ValueError):
    """Raised when a log record or line has the right type but unusable content."""


@dataclass(frozen=True)
class RedactionCount:
    """How many times one rule fired."""

    rule: str
    count: int

    def __post_init__(self) -> None:
        if not isinstance(self.rule, str) or not self.rule:
            raise LogRedactError("rule must be a non-empty string")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 1:
            raise LogRedactError("count must be a positive int")


@dataclass(frozen=True)
class RedactedRecord:
    """Redacted data plus the rules that fired, sorted by rule name."""

    data: dict[str, Any]
    counts: tuple[RedactionCount, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return sum(item.count for item in self.counts)


def _redact_string(text: str, counts: Counter[str]) -> str:
    def sub(pattern: re.Pattern[str], replacement: Any, rule: str, value: str) -> str:
        new, n = pattern.subn(replacement, value)
        if n:
            counts[rule] += n
        return new

    text = sub(_BEARER_RE, lambda m: f"{m.group(1)} {REDACTED}", "bearer", text)
    text = sub(_URL_USERINFO_RE, lambda m: f"{m.group(1)}{REDACTED}@", "url_userinfo", text)

    def assignment(m: re.Match[str]) -> str:
        key, separator, value = m.group(1), m.group(2), m.group(3)
        if value == REDACTED:
            return m.group(0)
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            return f"{key}{separator}{value[0]}{REDACTED}{value[0]}"
        return f"{key}{separator}{REDACTED}"

    new, n = _ASSIGNMENT_RE.subn(assignment, text)
    if n:
        counts["assignment"] += n
    text = new
    text = sub(_TOKEN_SHAPE_RE, REDACTED, "token_shape", text)
    text = sub(_EMAIL_RE, REDACTED, "email", text)
    return text


def _is_secret_key(key: str) -> bool:
    normalized = "".join(ch for ch in key.lower() if ch.isalnum())
    return normalized in _SECRET_KEY_NAMES or normalized.endswith(("password", "secret", "token"))


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, credentials, key shapes and emails redacted."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _redact_string(text, Counter())


def _walk(value: Any, counts: Counter[str], depth: int, stack: frozenset[int]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nests deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise LogRedactError("non-finite float values are not allowed")
        return value
    if isinstance(value, str):
        return _redact_string(value, counts)
    if isinstance(value, Mapping) or (isinstance(value, Sequence) and not isinstance(value, bytes | bytearray)):
        if id(value) in stack:
            raise LogRedactError("record contains a reference cycle")
        inner = stack | {id(value)}
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"record keys must be str, not {type(key).__name__}")
                if _is_secret_key(key) and item is not None:
                    counts["sensitive_key"] += 1
                    out[key] = REDACTED
                else:
                    out[key] = _walk(item, counts, depth + 1, inner)
            return out
        return [_walk(item, counts, depth + 1, inner) for item in value]
    raise TypeError(f"unsupported value type in record: {type(value).__name__}")


def _counts_tuple(counts: Counter[str]) -> tuple[RedactionCount, ...]:
    return tuple(RedactionCount(rule, counts[rule]) for rule in sorted(counts) if counts[rule] > 0)


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Redact a JSON-like mapping and return the redacted copy with rule counts."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    counts: Counter[str] = Counter()
    data = _walk(record, counts, 1, frozenset())
    return RedactedRecord(data=data, counts=_counts_tuple(counts))


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"JSON constant {name} is not allowed in log records")


def redact_json_line(line: str) -> str:
    """Parse one JSON object log line, redact it and return canonical JSON."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    stripped = line.strip()
    if not stripped:
        raise LogRedactError("log line is empty")
    try:
        parsed = json.loads(stripped, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"log line is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError("log line must be a JSON object")
    result = redact_record(parsed)
    return json.dumps(result.data, sort_keys=True, separators=(",", ":"), allow_nan=False)

"""Redact secrets from structured JSON log records deterministically.

Pure standard library.  :func:`redact_record` takes a JSON-like log record (a
mapping whose values may be nested mappings, lists, strings, numbers, booleans
or ``None``) and returns a new record in which:

- ``Bearer <token>`` credentials are replaced by ``Bearer [REDACTED]``;
- API keys in ``key=value`` / ``key: value`` form and well-known key prefixes
  (``sk-``, ``pk-``, ``ghp_``, ``AKIA...``) are replaced by ``[REDACTED]``;
- email addresses are replaced by ``[EMAIL]``;
- values under credential-looking field names (``password``, ``secret``,
  ``token``, ``api_key``, ...) are replaced by ``[REDACTED]`` whatever they hold.

The input is never mutated.  Output dictionaries are built with keys in sorted
order, so the same input always yields the same output and serialisation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "REDACTED",
    "EMAIL_REPLACEMENT",
    "RedactionReport",
    "redact_record",
    "redact_json_line",
    "redact_text",
]

REDACTED = "[REDACTED]"
EMAIL_REPLACEMENT = "[EMAIL]"

_MAX_DEPTH = 50

_BEARER_RE = re.compile(r"(?i)\bBearer\s+([A-Za-z0-9\-._~+/]+=*)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_KEYVALUE_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|x-api-key|access[_-]?token|auth[_-]?token|"
    r"password|passwd|secret|client[_-]?secret)\b(\s*[=:]\s*)(\"?)([^\s\"&,;]+)(\3)"
)
_PREFIXED_KEY_RE = re.compile(
    r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_\-]{8,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bAKIA[0-9A-Z]{16}\b"
)

_CREDENTIAL_FIELD_RE = re.compile(
    r"(?i)(password|passwd|secret|token|api[_-]?key|apikey|credential|authorization|private[_-]?key)"
)


@dataclass
class RedactionReport:
    """Counts of redactions applied by :func:`redact_record`."""

    bearer_tokens: int = 0
    api_keys: int = 0
    emails: int = 0
    credential_fields: int = 0
    fields: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.bearer_tokens + self.api_keys + self.emails + self.credential_fields


def redact_text(text: str, report: RedactionReport | None = None) -> str:
    """Redact bearer tokens, API keys and emails inside a string.

    Raises :class:`TypeError` if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    counts = report if report is not None else RedactionReport()

    def bearer(_: re.Match[str]) -> str:
        counts.bearer_tokens += 1
        return f"Bearer {REDACTED}"

    def keyvalue(m: re.Match[str]) -> str:
        counts.api_keys += 1
        quote = m.group(3)
        return f"{m.group(1)}{m.group(2)}{quote}{REDACTED}{quote}"

    def prefixed(_: re.Match[str]) -> str:
        counts.api_keys += 1
        return REDACTED

    def email(_: re.Match[str]) -> str:
        counts.emails += 1
        return EMAIL_REPLACEMENT

    out = _BEARER_RE.sub(bearer, text)
    out = _KEYVALUE_RE.sub(keyvalue, out)
    out = _PREFIXED_KEY_RE.sub(prefixed, out)
    out = _EMAIL_RE.sub(email, out)
    return out


def _redact_value(value: Any, path: str, depth: int, report: RedactionReport) -> Any:
    if depth > _MAX_DEPTH:
        raise ValueError(f"record nested deeper than {_MAX_DEPTH} levels at {path!r}")
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, report)
    if isinstance(value, (list, tuple)):
        return [_redact_value(v, f"{path}[{i}]", depth + 1, report) for i, v in enumerate(value)]
    if isinstance(value, str):
        return redact_text(value, report)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"unsupported value type at {path!r}: {type(value).__name__}")


def _redact_mapping(record: Mapping[Any, Any], path: str, depth: int, report: RedactionReport) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in sorted(record, key=lambda k: str(k)):
        if not isinstance(key, str):
            raise TypeError(f"record keys must be strings, got {type(key).__name__} at {path!r}")
        child_path = f"{path}.{key}" if path else key
        value = record[key]
        if _CREDENTIAL_FIELD_RE.search(key) and value is not None and not isinstance(value, Mapping):
            report.credential_fields += 1
            report.fields.append(child_path)
            out[key] = REDACTED
        else:
            out[key] = _redact_value(value, child_path, depth, report)
    return out


def redact_record(record: Mapping[str, Any]) -> tuple[dict[str, Any], RedactionReport]:
    """Return ``(redacted_copy, report)`` for a structured JSON log record.

    Raises :class:`TypeError` if ``record`` is not a mapping, has non-string
    keys, or holds unsupported value types, and :class:`ValueError` if it is
    nested deeper than 50 levels.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    report = RedactionReport()
    redacted = _redact_mapping(record, "", 0, report)
    return redacted, report


def redact_json_line(line: str) -> str:
    """Redact one JSON log line and return it as compact, sorted-key JSON.

    Raises :class:`TypeError` if ``line`` is not a string, and
    :class:`ValueError` if it is empty, not valid JSON, or not a JSON object.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    if not line.strip():
        raise ValueError("log line is empty")
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"log line is not valid JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise ValueError("log line must be a JSON object")
    redacted, _ = redact_record(parsed)
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

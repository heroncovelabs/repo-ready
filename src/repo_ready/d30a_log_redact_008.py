"""Deterministically redact secrets from structured JSON log records (variant d30a-008).

Public API:

- ``redact_text(text)`` returns ``text`` with bearer tokens, key/value API keys
  and tokens, well-known token shapes, URL credentials and email addresses
  replaced by markers.
- ``redact_record(record)`` walks a mapping of JSON-like values. Values under
  secret-named keys (``password``, ``api_key``, ``authorization``, ...) are
  replaced wholesale; string values are passed through ``redact_text``. It
  returns a ``RedactionResult`` listing every redaction by JSON path.
- ``redact_json_line(line)`` parses one JSON object from text and redacts it.

Invalid input raises ``LogRedactError`` (a ``ValueError``); wrong types raise
``TypeError`` only where the value is not a string / mapping at all. Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32

# Object keys whose values are secrets regardless of their content.
_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "password",
        "passwd",
        "pwd",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "api_key",
        "apikey",
        "api_secret",
        "x_api_key",
        "private_key",
        "credential",
        "credentials",
        "session_cookie",
        "cookie",
        "set_cookie",
    }
)

# Applied in this fixed order; each entry is (rule name, pattern, replacement).
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "Bearer " + REDACTED,
    ),
    (
        "token_shape",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|xox[abpr]-[A-Za-z0-9-]{10,}"
            r"|AKIA[0-9A-Z]{16})\b"
        ),
        REDACTED,
    ),
    (
        "key_value_secret",
        re.compile(
            r"(?i)\b((?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret"
            r"|secret|password|passwd|token)\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
        ),
        r"\1" + REDACTED,
    ),
    (
        "url_credentials",
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@"),
        r"\1" + REDACTED + "@",
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED_EMAIL,
    ),
)


class LogRedactError(ValueError):
    """Raised when a log record or line is malformed or exceeds the allowed bounds."""


@dataclass(frozen=True)
class Redaction:
    """One redaction: the JSON path it happened at and the rule that matched."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus the ordered list of redactions made."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)

    def to_json(self) -> str:
        """Serialize the redacted record as compact JSON with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _apply_text_rules(text: str) -> tuple[str, list[str]]:
    rules_hit: list[str] = []
    for name, pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        if count:
            rules_hit.append(name)
    return text, rules_hit


def redact_text(text: str) -> str:
    """Return ``text`` with secrets and email addresses replaced by markers."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _apply_text_rules(text)[0]


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return normalized in _SENSITIVE_KEYS


def _redact_value(value: Any, path: str, depth: int, hits: list[Redaction]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path}")
        return value
    if isinstance(value, str):
        redacted, rules_hit = _apply_text_rules(value)
        hits.extend(Redaction(path, rule) for rule in rules_hit)
        return redacted
    if isinstance(value, list | tuple):
        return [_redact_value(item, f"{path}[{index}]", depth + 1, hits) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, hits)
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _redact_mapping(record: Mapping[Any, Any], path: str, depth: int, hits: list[Redaction]) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    out: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise LogRedactError(f"object keys must be str, not {type(key).__name__}, at {path}")
        child_path = f"{path}.{key}"
        if _is_sensitive_key(key) and value is not None:
            out[key] = REDACTED
            hits.append(Redaction(child_path, "sensitive_key"))
        else:
            out[key] = _redact_value(value, child_path, depth, hits)
    return out


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-like mapping, returning a new dict and the redactions made."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    hits: list[Redaction] = []
    redacted = _redact_mapping(record, "$", 0, hits)
    return RedactionResult(record=redacted, redactions=tuple(hits))


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-standard JSON constant {name} is not allowed")


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object from ``line`` and redact it."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("log line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    return redact_record(parsed)

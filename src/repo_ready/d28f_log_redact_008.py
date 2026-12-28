"""Deterministic redaction of secrets in structured JSON log records (variant d28f-008).

Public API:

- ``redact_text(text)`` redacts bearer tokens, URL credentials, ``key=value``
  style API keys / passwords / tokens, well-known API key shapes and e-mail
  addresses inside a single string.
- ``redact_record(record)`` walks a JSON-compatible mapping, redacts every string
  and every value stored under a secret-named key, and returns a
  ``RedactionResult`` with the redacted record and the sorted JSON-pointer-style
  paths that changed.
- ``redact_json_line(line)`` does the same for one JSON-encoded log record and
  returns the re-serialised line.

Input validation: a non-string ``text``/``line`` or a non-mapping ``record``
raises ``TypeError``; malformed content (bad JSON, non-object JSON, non-string
keys, unsupported value types, non-finite floats, nesting deeper than
``MAX_DEPTH``) raises ``LogRedactError``, a ``ValueError`` subclass. Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

_SECRET_KEY_FRAGMENTS = (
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

# Credentials embedded in a URL: scheme://user:password@host -> keep user, redact password.
_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://[^\s/:@]+:)([^\s/@]+)(@)")
# key=value / key: value pairs for secret-named keys; quoted values may contain spaces.
_KEY_VALUE = re.compile(
    r"(?i)\b((?:api[_\-]?key|access[_\-]?token|auth[_\-]?token|token|secret|client[_\-]?secret|password|passwd|pwd)"
    r"[\"']?\s*[=:]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s\"',;&]+)"
)
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]+")
# Well-known API key / token shapes.
_TOKEN_SHAPES = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{8,}|xox[abprs]-[A-Za-z0-9\-]{8,}|AKIA[0-9A-Z]{12,})\b"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or line has malformed or unsupported content."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the sorted paths of the values that were changed."""

    record: dict[str, Any]
    paths: tuple[str, ...]

    @property
    def count(self) -> int:
        """Number of redacted values."""
        return len(self.paths)


def redact_text(text: str) -> str:
    """Return ``text`` with secrets and e-mail addresses replaced by ``REDACTED``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    out = _URL_CREDENTIALS.sub(lambda m: m.group(1) + REDACTED + m.group(3), text)
    out = _KEY_VALUE.sub(lambda m: m.group(1) + REDACTED, out)
    out = _BEARER.sub("Bearer " + REDACTED, out)
    out = _TOKEN_SHAPES.sub(REDACTED, out)
    return _EMAIL.sub(REDACTED, out)


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _pointer(parent: str, token: str) -> str:
    escaped = token.replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def _walk(value: Any, path: str, depth: int, found: list[str]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"nesting deeper than {MAX_DEPTH} at {path or '/'}")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path or '/'}")
        return value
    if isinstance(value, str):
        redacted = redact_text(value)
        if redacted != value:
            found.append(path or "/")
        return redacted
    if isinstance(value, list):
        return [_walk(item, _pointer(path, str(index)), depth + 1, found) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
            child = _pointer(path, key)
            if item is not None and _is_secret_key(key):
                result[key] = REDACTED
                found.append(child)
            else:
                result[key] = _walk(item, child, depth + 1, found)
        return result
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-compatible log record and report the changed paths in sorted order."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    found: list[str] = []
    redacted = _walk(record, "", 0, found)
    return RedactionResult(record=redacted, paths=tuple(sorted(set(found))))


def redact_json_line(line: str) -> str:
    """Redact one JSON-encoded log record and return it re-serialised on a single line."""
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

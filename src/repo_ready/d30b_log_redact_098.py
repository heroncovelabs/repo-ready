"""Redact credentials from structured JSON log records (variant d30b-098).

Public API:

- ``redact_text(text)`` applies the ordered regex rules to one string and
  returns the redacted string;
- ``redact_record(record)`` walks a JSON-like mapping (dicts, lists, strings,
  finite numbers, booleans and ``None``) and returns a :class:`RedactionResult`
  holding a redacted copy plus the sorted JSON pointers that were changed;
- ``redact_log_line(line)`` parses one JSON object log line, redacts it and
  returns it serialized with sorted keys, so the same input always yields the
  same output bytes.

Rules, applied in this fixed order to every string value:

1. credentials embedded in URLs (``scheme://user:pass@host``);
2. ``Bearer`` tokens in authorization headers;
3. well-known API key shapes (AWS ``AKIA``, GitHub ``ghp_``, Slack ``xoxb-``/
   ``xoxp-``, OpenAI-style ``sk-``);
4. ``key=value`` / ``"key": "value"`` pairs whose key names a secret;
5. email addresses.

Values stored under a secret-named key (``password``, ``api_key``,
``access_token``, ``authorization``, ...) are replaced wholesale when they are
scalars. Only the Python standard library is used.

Errors: wrong argument types raise ``TypeError``; well-formed-looking but
invalid data (non-finite floats, nesting deeper than :data:`MAX_DEPTH`, a log
line that is not a JSON object) raises :class:`LogRedactError`, a ``ValueError``.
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
    "redact_log_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

_URL_CREDENTIALS = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]+=*")
_API_KEY_SHAPES = re.compile(
    r"(?<![A-Za-z0-9_])(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|xox[bp]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{16,})"
)
_KEY_VALUE = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|token|secret|password|passwd)"
    r"[\"']?\s*[=:]\s*[\"']?)([^\s\"',&;}]+)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_SENSITIVE_KEY = re.compile(
    r"(?i)(?:^|[_\-.])(?:password|passwd|secret|token|authorization|credentials?|api[_-]?key|apikey|private[_-]?key)$"
)
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


class LogRedactError(ValueError):
    """Raised for well-typed input that is not a valid log record."""


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Outcome of :func:`redact_record`.

    ``record`` is a new dict; the input is never modified. ``redacted_paths``
    lists the RFC 6901 JSON pointers (``/a/0/b``) of every changed value, sorted
    ascending and without duplicates.
    """

    record: dict[str, Any]
    redacted_paths: tuple[str, ...]


def _redact_bearer(match: re.Match[str]) -> str:
    return f"{match.group(1)} {REDACTED}"


def _redact_key_value(match: re.Match[str]) -> str:
    if match.group(2) == REDACTED:
        return match.group(0)
    return f"{match.group(1)}{REDACTED}"


def redact_text(text: str) -> str:
    """Return ``text`` with every credential pattern replaced by ``[REDACTED]``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    result = _URL_CREDENTIALS.sub(lambda m: f"{m.group(1)}{REDACTED}@", text)
    result = _BEARER.sub(_redact_bearer, result)
    result = _API_KEY_SHAPES.sub(REDACTED, result)
    result = _KEY_VALUE.sub(_redact_key_value, result)
    return _EMAIL.sub(REDACTED, result)


def _is_sensitive_key(key: str) -> bool:
    return _SENSITIVE_KEY.search(_CAMEL_BOUNDARY.sub("_", key)) is not None


def _pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _walk(value: Any, pointer: str, depth: int, changed: set[str]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {pointer or '/'}")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {pointer or '/'}")
        return value
    if isinstance(value, str):
        redacted = redact_text(value)
        if redacted != value:
            changed.add(pointer)
        return redacted
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"record keys must be str, not {type(key).__name__}, at {pointer or '/'}")
            child = f"{pointer}/{_pointer_token(key)}"
            if _is_sensitive_key(key) and item is not None and not isinstance(item, Mapping | list | tuple):
                if not isinstance(item, str | int | float | bool):
                    raise TypeError(f"unsupported value type {type(item).__name__} at {child}")
                if isinstance(item, float) and not math.isfinite(item):
                    raise LogRedactError(f"non-finite number at {child}")
                if item != REDACTED:
                    changed.add(child)
                out[key] = REDACTED
            else:
                out[key] = _walk(item, child, depth + 1, changed)
        return out
    if isinstance(value, list | tuple):
        return [_walk(item, f"{pointer}/{index}", depth + 1, changed) for index, item in enumerate(value)]
    raise TypeError(f"unsupported value type {type(value).__name__} at {pointer or '/'}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted copy of a structured log record.

    The top level must be a mapping with string keys. Nested values may be
    dicts, lists/tuples, strings, ints, finite floats, booleans or ``None``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    changed: set[str] = set()
    result = _walk(record, "", 0, changed)
    return RedactionResult(record=result, redacted_paths=tuple(sorted(changed)))


def redact_log_line(line: str) -> str:
    """Redact one JSON-object log line and return it as canonical JSON.

    Keys are sorted and separators are fixed, so equal records give equal output.
    Malformed JSON, a non-object top level or invalid numbers raise
    :class:`LogRedactError`.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError(f"log line is not valid JSON: {exc}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    redacted = redact_record(parsed).record
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)

"""Redact credentials from structured JSON log records (variant d30b-138).

Public API:

- ``redact_text(text)`` redacts bearer tokens, token-shaped API keys
  (``AKIA``, ``gh*_``, ``xox*-``, ``sk-``), ``key=value`` / ``key: value``
  credential assignments, credentials embedded in URLs and email addresses
  in a single string.
- ``redact_record(record)`` walks a JSON-like mapping. Values under
  credential-named keys (``api_key``, ``token``, ``password``, ...) are
  replaced wholesale, and every string is passed through ``redact_text``.
  It returns a ``RedactionResult`` with the redacted record and the sorted
  dotted paths that were changed.
- ``redact_json_line(line)`` parses one JSON object, redacts it and returns
  canonical JSON (sorted keys, compact separators).

Validation: wrong argument types raise ``TypeError``. Malformed input (non-JSON
text, non-object JSON, non-string keys, non-finite floats, unsupported value
types, duplicate JSON keys, cycles, excessive nesting) raises ``LogRedactError``,
which subclasses ``ValueError``.

Only the Python standard library is used and every result is deterministic.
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
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

_SENSITIVE_KEY_FRAGMENTS = (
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


class LogRedactError(ValueError):
    """Raised when a log record or JSON line is malformed."""


@dataclass(frozen=True)
class RedactionResult:
    """Redacted record plus the sorted dotted paths whose values changed."""

    record: dict[str, Any]
    redacted_paths: tuple[str, ...] = field(default_factory=tuple)


# Token shapes that are secret wherever they appear.
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
)
_BEARER = re.compile(r"(\bbearer\s+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"(\b[a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"((?:api[_-]?key|access[_-]?key|private[_-]?key|authorization|password|passwd|secret|token))"
    r"(?![A-Za-z0-9])"
    r"(\s*[=:]\s*[\"']?)"
    r"[^\s\"',;&]+",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with credentials and email addresses replaced by ``REDACTED``."""
    value = _check_str(text, "text")
    value = _URL_CREDENTIALS.sub(lambda m: f"{m.group(1)}{m.group(2)}:{REDACTED}@", value)
    value = _BEARER.sub(lambda m: f"{m.group(1)}{REDACTED}", value)
    for pattern in _TOKEN_PATTERNS:
        value = pattern.sub(REDACTED, value)
    value = _ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", value)
    return _EMAIL.sub(REDACTED, value)


def _is_sensitive_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _walk(value: object, path: str, force: bool, depth: int, active: set[int], changed: list[str]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"nesting deeper than {MAX_DEPTH} levels at {path or '<root>'}")
    if value is None:
        return None
    if isinstance(value, bool) or isinstance(value, int):
        if force:
            changed.append(path)
            return REDACTED
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path or '<root>'}")
        if force:
            changed.append(path)
            return REDACTED
        return value
    if isinstance(value, str):
        if force:
            if value != REDACTED:
                changed.append(path)
            return REDACTED
        redacted = redact_text(value)
        if redacted != value:
            changed.append(path)
        return redacted
    if isinstance(value, Mapping):
        if id(value) in active:
            raise LogRedactError(f"cyclic structure at {path or '<root>'}")
        active.add(id(value))
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path or '<root>'}")
            child = f"{path}.{key}" if path else key
            child_force = force or _is_sensitive_key(key)
            out[key] = _walk(item, child, child_force, depth + 1, active, changed)
        active.discard(id(value))
        return out
    if isinstance(value, (list, tuple)):
        if id(value) in active:
            raise LogRedactError(f"cyclic structure at {path or '<root>'}")
        active.add(id(value))
        items = [
            _walk(item, f"{path}[{index}]", force, depth + 1, active, changed)
            for index, item in enumerate(value)
        ]
        active.discard(id(value))
        return items
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '<root>'}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-like log record without modifying the input.

    Raises ``TypeError`` if ``record`` is not a mapping and ``LogRedactError``
    if it contains malformed data.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    changed: list[str] = []
    result = _walk(record, "", False, 0, set(), changed)
    return RedactionResult(record=result, redacted_paths=tuple(sorted(set(changed))))


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite JSON constant {name}")


def _pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text and return canonical JSON.

    Keys are sorted and separators are compact, so equal records always
    serialise to the same string.
    """
    text = _check_str(line, "line")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_constant,
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    result = redact_record(parsed).record
    try:
        return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"cannot serialise redacted record: {exc}") from exc

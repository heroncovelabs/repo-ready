"""Redact secrets from structured JSON log records (variant d28f-178).

``redact_record(record)`` returns a redacted copy of one decoded log record and
``redact_json_line(line)`` does the same for one JSON-encoded log line. Two
kinds of redaction are applied:

- the whole value of a secret-named key (``password``, ``api_key``,
  ``Authorization``, ``session_token``, ...) becomes ``[REDACTED]``;
- inside every other string, bearer tokens, well-known API key shapes, URL
  credentials, ``password=...`` style assignments and email addresses are
  replaced in place.

Records are validated strictly: keys must be strings, values must be JSON
types (no NaN or infinity) and nesting may not exceed ``max_depth``. Error
messages name the offending location but never echo a value. Output keys are
sorted and redactions are reported sorted by path and rule, so results are
fully deterministic; redacting an already redacted record changes nothing.
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_NOT_REDACTED = r"(?!\[REDACTED\])"
# (rule, pattern, replacement) applied in order to every string value that is not under a secret key.
_STRING_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url-credentials",
        re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)" + _NOT_REDACTED + r"[^\s/@]+@", re.IGNORECASE),
        rf"\1{REDACTED}@",
    ),
    (
        "bearer-token",
        re.compile(r"\b(bearer)\s+" + _NOT_REDACTED + r"[A-Za-z0-9._~+/-]{8,}=*", re.IGNORECASE),
        rf"\1 {REDACTED}",
    ),
    (
        "api-key",
        re.compile(
            r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|gh[oprsu]_[A-Za-z0-9]{36,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}"
            r"|sk-[A-Za-z0-9_-]{20,})\b"
        ),
        REDACTED,
    ),
    (
        "credential-assignment",
        re.compile(
            r"(?<![A-Za-z0-9_-])([A-Za-z0-9_-]*(?:password|passwd|secret|token|api[_-]?key)[A-Za-z0-9_-]*"
            r"\s*[:=]\s*)" + _NOT_REDACTED + r"[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        rf"\1{REDACTED}",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
        REDACTED,
    ),
)


class LogRedactError(ValueError):
    """Raised when a record or log line is malformed or an option is invalid."""


@dataclass(frozen=True, order=True)
class Redaction:
    """One redacted location: ``path`` is a JSON pointer (``""`` is the record itself)."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus every redaction applied, sorted by path then rule."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_record(record: Mapping[str, Any], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Return a redacted copy of ``record``; the input is never modified.

    ``max_depth`` bounds container nesting, counting the record itself as depth 1.
    """
    _check_max_depth(max_depth)
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    _validate(record, "", 1, max_depth)
    redactions: set[Redaction] = set()
    redacted = _redact_value(record, "", redactions)
    return RedactionResult(record=redacted, redactions=tuple(sorted(redactions)))


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Redact one JSON log line and return it re-encoded compactly with sorted keys."""
    _check_max_depth(max_depth)
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object")
    result = redact_record(record, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise LogRedactError("max_depth must be an integer")
    if max_depth < 1:
        raise LogRedactError("max_depth must be at least 1")


def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite number {name}")


def _child_path(path: str, key: str | int) -> str:
    return f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"


def _validate(value: Any, path: str, depth: int, max_depth: int) -> None:
    location = path or "record"
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{location}: numbers must be finite")
        return
    if isinstance(value, (Mapping, list, tuple)):
        if depth > max_depth:
            raise LogRedactError(f"{location}: nesting exceeds max_depth {max_depth}")
        if isinstance(value, Mapping):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"{location}: keys must be strings")
                _validate(child, _child_path(path, key), depth + 1, max_depth)
        else:
            for index, child in enumerate(value):
                _validate(child, _child_path(path, index), depth + 1, max_depth)
        return
    raise LogRedactError(f"{location}: unsupported value type {type(value).__name__}")


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: Any, path: str, redactions: set[Redaction]) -> Any:
    if isinstance(value, str):
        return _redact_string(value, path, redactions)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in sorted(value):
            child = value[key]
            child_path = _child_path(path, key)
            if _is_secret_key(key) and child is not None and child != REDACTED:
                redactions.add(Redaction(child_path, "secret-key"))
                result[key] = REDACTED
            else:
                result[key] = _redact_value(child, child_path, redactions)
        return result
    if isinstance(value, (list, tuple)):
        return [_redact_value(child, _child_path(path, index), redactions) for index, child in enumerate(value)]
    return value


def _redact_string(text: str, path: str, redactions: set[Redaction]) -> str:
    for rule, pattern, replacement in _STRING_RULES:
        text, count = pattern.subn(replacement, text)
        if count:
            redactions.add(Redaction(path, rule))
    return text

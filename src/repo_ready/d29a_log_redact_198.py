"""Redact secrets from structured JSON log records (variant d29a-198).

Public API:

- ``redact_text(text)`` scrubs bearer tokens, well-known API key shapes,
  ``key=value`` credentials, credentials embedded in URLs and email addresses
  from a single string.
- ``redact_record(record)`` walks a JSON-like mapping, scrubs every string
  value, and replaces the value of any secret-named field (``password``,
  ``api_key``, ``token``, ...) with ``REDACTED``. Output keys are sorted.
- ``redact_json_line(line)`` parses one JSON object log line and returns the
  redacted record as canonical JSON text (sorted keys, compact separators).

Every function validates its arguments strictly and raises ``TypeError`` for
wrong types and ``ValueError`` for malformed content. Results are fully
deterministic and only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

__all__ = [
    "CATEGORIES",
    "MAX_DEPTH",
    "REDACTED",
    "RecordRedaction",
    "TextRedaction",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

CATEGORIES = ("api_key", "bearer_token", "credential", "email", "secret_field")

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a field as secret.
_SECRET_FIELD_FRAGMENTS = (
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

_URL_CREDENTIALS = re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]*://)([^\s/:@]+):([^\s/@]+)@")
_BEARER = re.compile(r"\b(Bearer)\s+([A-Za-z0-9._~+/=\-]{8,})", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"\b(api[_-]?key|x-api-key|access[_-]?token|auth[_-]?token|client[_-]?secret"
    r"|password|passwd|secret|token)(\s*[:=]\s*)([\"']?)([^\s\"',;&]+)",
    re.IGNORECASE,
)
_TOKEN_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: the scrubbed text and per-category counts."""

    text: str
    counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RecordRedaction:
    """Result of ``redact_record``: the scrubbed record and per-category counts."""

    record: dict[str, object]
    counts: tuple[tuple[str, int], ...]


class _Tally:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def add(self, category: str, amount: int = 1) -> None:
        self._counts[category] = self._counts.get(category, 0) + amount

    def freeze(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(self._counts.items()))


def _replace(
    pattern: re.Pattern[str],
    text: str,
    category: str,
    tally: _Tally,
    repl: Callable[[re.Match[str]], str],
) -> str:
    def wrapped(match: re.Match[str]) -> str:
        new = repl(match)
        if new != match.group(0):
            tally.add(category)
        return new

    return pattern.sub(wrapped, text)


def _scrub(text: str, tally: _Tally) -> str:
    text = _replace(
        _URL_CREDENTIALS,
        text,
        "credential",
        tally,
        lambda m: f"{m.group(1)}{REDACTED}@",
    )
    text = _replace(
        _BEARER,
        text,
        "bearer_token",
        tally,
        lambda m: m.group(0) if m.group(2) == REDACTED else f"{m.group(1)} {REDACTED}",
    )

    def key_value(m: re.Match[str]) -> str:
        if m.group(4) == REDACTED:
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}{m.group(3)}{REDACTED}"

    text = _replace(_KEY_VALUE, text, "credential", tally, key_value)
    for shape in _TOKEN_SHAPES:
        text = _replace(shape, text, "api_key", tally, lambda _m: REDACTED)
    text = _replace(_EMAIL, text, "email", tally, lambda _m: REDACTED)
    return text


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: object) -> TextRedaction:
    """Scrub secrets from one string. Raises TypeError if ``text`` is not a str."""
    _require_str(text, "text")
    tally = _Tally()
    return TextRedaction(text=_scrub(text, tally), counts=tally.freeze())


def _is_secret_field(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_FIELD_FRAGMENTS)


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number")
        return
    raise TypeError(f"{path} has unsupported type {type(value).__name__}")


def _walk(value: object, path: str, depth: int, tally: _Tally) -> object:
    if depth > MAX_DEPTH:
        raise ValueError(f"{path} exceeds maximum nesting depth {MAX_DEPTH}")
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"{path} has a non-str key of type {type(key).__name__}")
        for key in sorted(value):
            child_path = f"{path}.{key}"
            child = value[key]
            if _is_secret_field(key) and child is not None and not isinstance(child, (Mapping, list, tuple)):
                _check_scalar(child, child_path)
                tally.add("secret_field")
                out[key] = REDACTED
            else:
                out[key] = _walk(child, child_path, depth + 1, tally)
        return out
    if isinstance(value, (list, tuple)):
        return [_walk(item, f"{path}[{i}]", depth + 1, tally) for i, item in enumerate(value)]
    _check_scalar(value, path)
    if isinstance(value, str):
        return _scrub(value, tally)
    return value


def redact_record(record: object) -> RecordRedaction:
    """Redact a JSON-like mapping.

    Keys must be str. Values may be str, int, bool, None, finite float, or
    nested mappings/lists/tuples of those (depth at most ``MAX_DEPTH``).
    Output keys are sorted; the input is not modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    tally = _Tally()
    scrubbed = _walk(record, "record", 1, tally)
    assert isinstance(scrubbed, dict)
    return RecordRedaction(record=scrubbed, counts=tally.freeze())


def _reject_constant(name: str) -> None:
    raise ValueError(f"invalid JSON constant {name}")


def redact_json_line(line: object) -> str:
    """Redact one JSON object log line and return canonical JSON text.

    Raises TypeError for a non-str argument and ValueError for blank input,
    invalid JSON, a top-level value that is not an object, or content that
    ``redact_record`` rejects.
    """
    _require_str(line, "line")
    if not line.strip():
        raise ValueError("line must not be blank")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("line is nested too deeply") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"line is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("line must hold a JSON object")
    result = redact_record(parsed).record
    return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)

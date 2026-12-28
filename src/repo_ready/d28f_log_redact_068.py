"""Redact credentials from structured JSON log records (variant d28f-068).

The public functions are:

- ``redact_text_with_count(text)`` / ``redact_text(text)``: replace bearer
  tokens, token-shaped API keys, PEM private key blocks, credentials embedded
  in URLs, secret-named ``key=value`` / ``key: value`` assignments and email
  addresses inside a string.
- ``redact_value(value)``: walk a JSON-like value (dict, list/tuple, str, int,
  float, bool, None). Values stored under secret-named keys are replaced
  wholesale; every string is passed through ``redact_text``.
- ``redact_record(record)``: ``redact_value`` for a mapping with string keys,
  returning a new dict that keeps the input key order.
- ``redact_json_line(line)``: parse one JSON object, redact it and serialise it
  back with sorted keys and compact separators, so the same record always gives
  the same output bytes.

Invalid input raises ``LogRedactError`` (a ``ValueError`` subclass). Only the
Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, TypeAlias

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "JSONValue",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
    "redact_text_with_count",
    "redact_value",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 64

JSONValue: TypeAlias = "dict[str, JSONValue] | list[JSONValue] | str | int | float | bool | None"


class LogRedactError(ValueError):
    """Raised when a log record or redaction argument is malformed."""


@dataclass(frozen=True)
class RedactionResult:
    """Redacted text plus the number of replacements made."""

    text: str
    replacements: int


# Fragment that marks a key name (or assignment key) as holding a secret.
_SECRET_KEY_FRAGMENT = (
    r"(?:api[_-]?key|access[_-]?token|auth[_-]?token|authorization|secret|password|passwd|token|credential)"
)
_SECRET_KEY_RE: Final[re.Pattern[str]] = re.compile(_SECRET_KEY_FRAGMENT, re.IGNORECASE)

_PEM_BLOCK: Final[re.Pattern[str]] = re.compile(
    r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_URL_CREDENTIALS: Final[re.Pattern[str]] = re.compile(r"(?P<head>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE)
_BEARER: Final[re.Pattern[str]] = re.compile(r"(?P<head>\bbearer\s+)(?P<value>[A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE)
_TOKEN_SHAPES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
)
_ASSIGNMENT: Final[re.Pattern[str]] = re.compile(
    r"(?P<key>[A-Za-z0-9_.-]*" + _SECRET_KEY_FRAGMENT + r"[A-Za-z0-9_.-]*)"
    r"(?P<sep>[\"']?\s*[:=]\s*)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s\"',;&]+)",
    re.IGNORECASE,
)
_EMAIL: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


_Replacement: TypeAlias = "str | Callable[[re.Match[str]], str]"


def _check_text(text: object, name: str) -> str:
    if not isinstance(text, str):
        raise LogRedactError(f"{name} must be str, not {type(text).__name__}")
    return text


def _sub_value(match: re.Match[str]) -> str:
    return f"{match.group('head')}{REDACTED}"


def _sub_assignment(match: re.Match[str]) -> str:
    value = match.group("value")
    if value in (REDACTED, f'"{REDACTED}"', f"'{REDACTED}'"):
        return match.group(0)
    if value[0] in "\"'" and len(value) >= 2 and value[-1] == value[0]:
        replacement = f"{value[0]}{REDACTED}{value[0]}"
    else:
        replacement = REDACTED
    return f"{match.group('key')}{match.group('sep')}{replacement}"


def redact_text_with_count(text: str) -> RedactionResult:
    """Redact credentials in ``text`` and report how many spans were replaced."""
    current = _check_text(text, "text")
    total = 0
    steps: tuple[tuple[re.Pattern[str], _Replacement], ...] = (
        (_PEM_BLOCK, REDACTED),
        (_URL_CREDENTIALS, _sub_value),
        (_BEARER, _sub_value),
        *((shape, REDACTED) for shape in _TOKEN_SHAPES),
        (_ASSIGNMENT, _sub_assignment),
        (_EMAIL, REDACTED),
    )
    for pattern, repl in steps:
        current, count = pattern.subn(repl, current)
        total += count
    return RedactionResult(text=current, replacements=total)


def redact_text(text: str) -> str:
    """Return ``text`` with credentials redacted (see ``redact_text_with_count``)."""
    return redact_text_with_count(text).text


def _is_sensitive_key(key: str) -> bool:
    return _SECRET_KEY_RE.search(key) is not None


def _check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")


def _redact(value: object, depth: int) -> JSONValue:
    _check_depth(depth)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite float is not a valid JSON log value")
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        out: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
            if _is_sensitive_key(key) and not isinstance(item, (Mapping, list, tuple)):
                out[key] = REDACTED
            else:
                out[key] = _redact(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_redact(item, depth + 1) for item in value]
    raise LogRedactError(f"unsupported log value type: {type(value).__name__}")


def redact_value(value: object) -> JSONValue:
    """Return a redacted copy of a JSON-like ``value``.

    Raises ``LogRedactError`` for unsupported types (sets, bytes, objects),
    non-str mapping keys, non-finite floats and nesting deeper than ``MAX_DEPTH``.
    """
    return _redact(value, 0)


def redact_record(record: Mapping[str, object]) -> dict[str, JSONValue]:
    """Return a redacted copy of a structured log ``record``.

    ``record`` must be a mapping with string keys. The result keeps the input
    key order; an empty mapping gives an empty dict.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, not {type(record).__name__}")
    result = redact_value(record)
    assert isinstance(result, dict)
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-standard JSON constant {name} is not allowed")


def redact_json_line(line: str) -> str:
    """Redact one JSON log line holding a JSON object.

    The output is compact JSON with sorted keys, so equal records always
    serialise to identical text. Non-object JSON, malformed JSON and
    non-standard constants (``NaN``, ``Infinity``) raise ``LogRedactError``.
    """
    text = _check_text(line, "line")
    try:
        parsed = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must hold a JSON object, not {type(parsed).__name__}")
    redacted = redact_record(parsed)
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

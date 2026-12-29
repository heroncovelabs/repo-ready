"""Redact secrets from structured JSON log records (variant d29a-098).

Public API:

- ``redact_text(text)`` replaces bearer tokens, API-key-like token shapes,
  ``key=value`` / ``"key": "value"`` assignments to secret-named keys, URL
  passwords and email addresses inside a string.
- ``redact_record(record)`` walks a JSON-compatible mapping. Values under
  secret-named keys (``password``, ``api_key``, ``token``, ``authorization``,
  ...) are replaced wholesale; strings get ``redact_text``. The input is never
  modified.
- ``redact_json_line(line)`` does the same for one JSON object encoded as text
  and returns canonical JSON (sorted keys, compact separators).

Results are deterministic: the same input always yields the same output, the
redacted JSON-pointer paths are sorted, and output keys are sorted. Invalid
input raises ``LogRedactError`` (a ``ValueError``) or ``TypeError`` for a
value of the wrong Python type; messages never echo record contents.

Only the Python standard library is used.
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
    "MAX_INT_MAGNITUDE",
    "MAX_NODES",
    "REDACTED",
    "LogRedactError",
    "RedactedRecord",
    "RedactionReport",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32
MAX_NODES = 10_000
MAX_INT_MAGNITUDE = 1 << 63

# Compacted (lower-cased, alphanumeric-only) key-name fragments that mark a value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "session",
    "token",
)

_BEARER = re.compile(r"\b(Bearer)\s+([A-Za-z0-9._~+/-]{8,}=*)", re.IGNORECASE)
_URL_PASSWORD = re.compile(r"\b([a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@", re.IGNORECASE)
_TOKEN_SHAPES = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)
_ASSIGNMENT = re.compile(
    r"(?P<prefix>(?<![\w.-])(?:api[_-]?key|apikey|access[_-]?key|secret[_-]?key|client[_-]?secret"
    r"|password|passwd|secret|token|auth[_-]?token|session[_-]?id)[\"']?\s*[:=]\s*[\"']?)"
    r"(?P<value>[^\s\"',;&}]+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?<![\w.+%-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")


class LogRedactError(ValueError):
    """Raised when a log record or JSON line is malformed or exceeds the limits."""


@dataclass(frozen=True)
class RedactionReport:
    """What was redacted: ``count`` substitutions across sorted JSON-pointer ``paths``."""

    count: int = 0
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted copy of a log record plus a report of what changed."""

    record: dict[str, Any]
    report: RedactionReport = field(default_factory=RedactionReport)


def _count_replace(pattern: re.Pattern[str], text: str, replace: Any) -> tuple[str, int]:
    """Apply ``replace`` (returns new text, or None to keep the match) for each match."""
    total = 0

    def substitute(match: re.Match[str]) -> str:
        nonlocal total
        result = replace(match)
        if result is None:
            return match.group(0)
        total += 1
        return result

    return pattern.sub(substitute, text), total


def _redact_text(text: str) -> tuple[str, int]:
    def url_password(m: re.Match[str]) -> str | None:
        if m.group(3) == REDACTED:
            return None
        return f"{m.group(1)}{m.group(2)}:{REDACTED}@"

    def bearer(m: re.Match[str]) -> str:
        return f"{m.group(1)} {REDACTED}"

    def assignment(m: re.Match[str]) -> str | None:
        if m.group("value") == REDACTED:
            return None
        return f"{m.group('prefix')}{REDACTED}"

    def keep_replacing(m: re.Match[str]) -> str:
        return REDACTED

    total = 0
    for pattern, replace in (
        (_URL_PASSWORD, url_password),
        (_BEARER, bearer),
        (_ASSIGNMENT, assignment),
    ):
        text, n = _count_replace(pattern, text, replace)
        total += n
    for shape in _TOKEN_SHAPES:
        text, n = _count_replace(shape, text, keep_replacing)
        total += n
    text, n = _count_replace(_EMAIL, text, keep_replacing)
    total += n
    return text, total


def redact_text(text: str) -> str:
    """Return ``text`` with every bearer token, API key, credential and email redacted."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _redact_text(text)[0]


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _escape_pointer(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


class _Walker:
    def __init__(self) -> None:
        self.nodes = 0
        self.count = 0
        self.paths: list[str] = []

    def walk(self, value: object, path: str, depth: int, secret: bool) -> Any:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise LogRedactError(f"record has more than {MAX_NODES} values")
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record is nested deeper than {MAX_DEPTH} levels")

        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key in value:
                if not isinstance(key, str):
                    raise TypeError(f"record keys must be str, not {type(key).__name__}")
                child = f"{path}/{_escape_pointer(key)}"
                out[key] = self.walk(value[key], child, depth + 1, secret or _is_secret_key(key))
            return out
        if isinstance(value, (list, tuple)):
            return [
                self.walk(item, f"{path}/{index}", depth + 1, secret)
                for index, item in enumerate(value)
            ]
        if value is None:
            return None
        if isinstance(value, bool):
            return self._scalar(value, path, secret)
        if isinstance(value, int):
            if abs(value) >= MAX_INT_MAGNITUDE:
                raise LogRedactError(f"integer at {path or '/'} is outside the supported range")
            return self._scalar(value, path, secret)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"float at {path or '/'} is not finite")
            return self._scalar(value, path, secret)
        if isinstance(value, str):
            if secret:
                return self._scalar(value, path, secret)
            new, n = _redact_text(value)
            if n:
                self.count += n
                self.paths.append(path)
            return new
        raise TypeError(f"unsupported value type {type(value).__name__} at {path or '/'}")

    def _scalar(self, value: Any, path: str, secret: bool) -> Any:
        if secret:
            if value == REDACTED:
                return value
            self.count += 1
            self.paths.append(path)
            return REDACTED
        return value


def redact_record(record: Mapping[str, object]) -> RedactedRecord:
    """Return a redacted deep copy of a JSON-compatible log ``record``.

    Keys must be str. Values may be None, bool, int (|value| < 2**63), finite
    float, str, list/tuple, or a mapping with str keys. Anything else raises
    ``TypeError``; out-of-range or deeply nested data raises ``LogRedactError``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    walker = _Walker()
    out = walker.walk(record, "", 0, False)
    report = RedactionReport(count=walker.count, paths=tuple(sorted(walker.paths)))
    return RedactedRecord(record=out, report=report)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"JSON constant {name} is not allowed")


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("JSON object has a duplicate key")
        result[key] = value
    return result


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text and return canonical redacted JSON.

    The line must hold exactly one JSON object. Output has sorted keys and
    compact separators, so equal records always produce equal lines.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(
            line,
            parse_constant=_reject_constant,
            object_pairs_hook=_object_pairs,
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError("line is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError("line must hold a JSON object")
    redacted = redact_record(parsed).record
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"))

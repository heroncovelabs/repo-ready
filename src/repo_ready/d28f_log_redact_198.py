"""Redact secrets from structured JSON log records (variant d28f-198).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with one ``RedactionFinding`` per location and rule:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``sessionId``, ...) are replaced wholesale;
- inside every other string, ``Bearer`` tokens, well-known API key shapes,
  ``key=value`` credential assignments, passwords embedded in URLs and email
  addresses are replaced in place.

``redact_json_line(line)`` applies the same rules to one JSON-encoded log line
and re-serialises it canonically. Locations are RFC 6901 JSON pointers.
Mapping keys are visited in sorted order, so output and findings are fully
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionFinding",
    "RedactionResult",
    "is_secret_key",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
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
    "sessionid",
    "token",
)

_NOT_REDACTED = r"(?!\[REDACTED\])"

# (rule, pattern, replacement) applied in order to every string value.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url-credential",
        re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)" + _NOT_REDACTED + r"[^\s/@]+@", re.IGNORECASE),
        r"\1" + REDACTED + "@",
    ),
    (
        "bearer-token",
        re.compile(r"\b(Bearer\s+)" + _NOT_REDACTED + r"[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
        r"\1" + REDACTED,
    ),
    (
        "api-key",
        re.compile(
            r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}|gh[oprsu]_[A-Za-z0-9]{36,}|xox[abposr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,})\b"
        ),
        REDACTED,
    ),
    (
        "credential",
        re.compile(
            r"\b((?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\s*[:=]\s*)"
            + _NOT_REDACTED
            + r"[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        r"\1" + REDACTED,
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED,
    ),
)


class LogRedactError(ValueError):
    """Raised when a log record or line is not valid JSON-compatible input."""


@dataclass(frozen=True)
class RedactionFinding:
    """``count`` matches of ``rule`` were redacted at JSON pointer ``pointer``."""

    pointer: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    record: dict[str, object]
    findings: tuple[RedactionFinding, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.findings)


def is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


class _Redactor:
    def __init__(self, max_depth: int) -> None:
        self.max_depth = max_depth
        self.findings: list[RedactionFinding] = []

    def value(self, value: object, pointer: str, depth: int) -> object:
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite number at {pointer or '/'}")
            return value
        if isinstance(value, str):
            return self.text(value, pointer)
        if depth >= self.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth={self.max_depth} at {pointer or '/'}")
        if isinstance(value, list):
            return [self.value(item, _pointer(pointer, index), depth + 1) for index, item in enumerate(value)]
        if isinstance(value, Mapping):
            return self.mapping(value, pointer, depth + 1)
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {pointer or '/'}")

    def mapping(self, mapping: Mapping[object, object], pointer: str, depth: int) -> dict[str, object]:
        for key in mapping:
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {pointer or '/'}")
        result: dict[str, object] = {}
        for key in sorted(mapping):  # type: ignore[type-var]
            child = _pointer(pointer, key)
            value = mapping[key]
            if is_secret_key(key) and value is not None and value != "":
                self.value(value, child, depth)  # still validate the hidden value
                self.findings.append(RedactionFinding(child, "secret-key", 1))
                result[key] = REDACTED
            else:
                result[key] = self.value(value, child, depth)
        return result

    def text(self, text: str, pointer: str) -> str:
        for rule, pattern, replacement in _TEXT_RULES:
            text, count = pattern.subn(replacement, text)
            if count:
                self.findings.append(RedactionFinding(pointer, rule, count))
        return text


def redact_record(record: Mapping[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Return a redacted, key-sorted copy of ``record`` and what was redacted.

    ``record`` must be a mapping with string keys whose values are JSON types
    (``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list``, mapping).
    Containers may nest at most ``max_depth`` levels below the record itself.
    The input is never mutated.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise LogRedactError("max_depth must be a non-negative integer")
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    redactor = _Redactor(max_depth)
    redacted = redactor.mapping(record, "", 0)
    return RedactionResult(redacted, tuple(redactor.findings))


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not allowed")


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Redact one JSON object log line and return it as canonical compact JSON."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a str, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"line is not valid JSON: {exc.msg} at position {exc.pos}") from None
    if not isinstance(record, dict):
        raise LogRedactError(f"line must encode a JSON object, got {type(record).__name__}")
    result = redact_record(record, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

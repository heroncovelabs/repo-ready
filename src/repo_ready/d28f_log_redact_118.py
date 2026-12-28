"""Redact credentials from structured JSON log records (variant d28f-118).

Public API:

- ``redact_text(text)`` returns ``text`` with bearer tokens, credential
  assignments (``api_key=...``, ``"password": "..."``), URL passwords, well-known
  token shapes and email addresses replaced by ``REDACTED``.
- ``redact_log_record(record)`` walks a JSON-like mapping and redacts every
  string it contains, plus the value of any secret-named key (``apiKey``,
  ``authorization``, ``password``, ...). It returns a ``RedactionResult`` whose
  ``record`` is a new dict; the input is never mutated.
- ``redact_json_log_line(line)`` parses one JSON object line and redacts it.

Every redaction is reported as a ``Redaction`` (JSON pointer path plus rule
name). Redactions are sorted by ``(path, rule)`` and de-duplicated, so output is
fully deterministic. Only the Python standard library is used.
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
    "Redaction",
    "RedactionResult",
    "is_secret_key",
    "redact_json_log_line",
    "redact_log_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a key as secret.
_SECRET_KEY_FRAGMENTS = (
    "apikey",
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "authorization",
    "password",
    "passwd",
    "privatekey",
    "secret",
    "token",
    "credential",
)

# Key names whose value is a credential when assigned in free text.
_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"([A-Za-z0-9_.-]*?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token"
    r"|authorization|passw(?:or)?d|secret|token|credentials?|private[_-]?key))"
    r"([\"']?\s*[:=]\s*)"
    r"([\"']?)"
    r"((?:Bearer\s+)?[^\s\"',;&{}\[\]]+)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"\bbearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<user>[^\s/:@]+):(?P<password>[^\s/@]+)@", re.IGNORECASE)
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

# (rule name, pattern) for token shapes that are secret wherever they appear.
_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("api-secret-key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
)


@dataclass(frozen=True)
class Redaction:
    """One redacted value: its JSON pointer (``""`` for the root) and the rule that fired."""

    path: str
    rule: str

    def __post_init__(self) -> None:
        _check_type("path", self.path, str)
        _check_type("rule", self.rule, str)


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the sorted, de-duplicated list of redactions made."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default=())

    def __post_init__(self) -> None:
        _check_type("record", self.record, dict)
        _check_type("redactions", self.redactions, tuple)
        for item in self.redactions:
            if not isinstance(item, Redaction):
                raise TypeError(f"redactions must contain Redaction items, got {type(item).__name__}")

    def to_json(self) -> str:
        """Render the redacted record as compact JSON with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")


def is_secret_key(key: str) -> bool:
    """Return True when a mapping key names a credential (``apiKey``, ``Authorization``, ...)."""
    _check_type("key", key, str)
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def redact_text(text: str) -> str:
    """Return ``text`` with credentials replaced by ``REDACTED``."""
    return _redact_text(text)[0]


def _redact_text(text: str) -> tuple[str, tuple[str, ...]]:
    """Redact ``text`` and return it with the names of the rules that fired, in rule order."""
    _check_type("text", text, str)
    fired: list[str] = []

    text, count = _ASSIGNMENT.subn(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{REDACTED}", text)
    if count:
        fired.append("credential-assignment")

    text, count = _BEARER.subn(f"Bearer {REDACTED}", text)
    if count:
        fired.append("bearer-token")

    text, count = _URL_CREDENTIALS.subn(lambda m: f"{m.group('scheme')}{m.group('user')}:{REDACTED}@", text)
    if count:
        fired.append("url-credentials")

    for rule, pattern in _TOKEN_SHAPES:
        text, count = pattern.subn(REDACTED, text)
        if count:
            fired.append(rule)

    text, count = _EMAIL.subn(REDACTED, text)
    if count:
        fired.append("email-address")

    return text, tuple(fired)


def redact_log_record(record: Mapping[str, object]) -> RedactionResult:
    """Redact a structured log record without mutating it.

    Strings are scanned with the text rules. The value of a secret-named key is
    replaced when it is a non-empty string or a number; nested containers under
    such keys are walked instead. ``None`` and booleans are left alone.

    Raises ``TypeError`` for non-mapping input, non-string keys, or unsupported
    value types, and ``ValueError`` for non-finite floats, cycles, or nesting
    deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    found: set[tuple[str, str]] = set()
    redacted = _walk(record, "", 0, set(), found)
    redactions = tuple(Redaction(path, rule) for path, rule in sorted(found))
    return RedactionResult(record=redacted, redactions=redactions)


def redact_json_log_line(line: str) -> RedactionResult:
    """Parse one JSON object log line and redact it.

    Raises ``TypeError`` for non-string input and ``ValueError`` when the line is
    not valid JSON or does not hold a JSON object.
    """
    _check_type("line", line, str)
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"log line is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"log line must hold a JSON object, got {type(parsed).__name__}")
    return redact_log_record(parsed)


def _pointer(parent: str, token: str | int) -> str:
    segment = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{segment}"


def _walk(value: object, path: str, depth: int, active: set[int], found: set[tuple[str, str]]) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        redacted, rules = _redact_text(value)
        found.update((path, rule) for rule in rules)
        return redacted
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path or '/'}")
        return value
    if isinstance(value, (Mapping, list, tuple)):
        if depth >= MAX_DEPTH:
            raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
        marker = id(value)
        if marker in active:
            raise ValueError(f"cycle detected at {path or '/'}")
        active.add(marker)
        try:
            if isinstance(value, Mapping):
                return _walk_mapping(value, path, depth, active, found)
            return [_walk(item, _pointer(path, index), depth + 1, active, found) for index, item in enumerate(value)]
        finally:
            active.discard(marker)
    raise TypeError(f"unsupported value type at {path or '/'}: {type(value).__name__}")


def _walk_mapping(value: Mapping[Any, Any], path: str, depth: int, active: set[int], found: set[tuple[str, str]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"mapping keys must be str at {path or '/'}, got {type(key).__name__}")
        child = _pointer(path, key)
        if is_secret_key(key) and (isinstance(item, (int, float, str)) and not isinstance(item, bool)):
            if isinstance(item, str) and item == "":
                result[key] = item
                continue
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"non-finite float at {child}")
            result[key] = REDACTED
            found.add((child, "secret-key"))
            continue
        result[key] = _walk(item, child, depth + 1, active, found)
    return result

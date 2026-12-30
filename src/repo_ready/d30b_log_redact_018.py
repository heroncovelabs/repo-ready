"""Deterministic redaction of secrets and personal identifiers in JSON log records.

Variant d30b-018 of the log_redact utility.  Standard library only.

Public API:

- ``redact_text(text)`` redacts bearer tokens, ``Authorization``-style
  credentials, ``key=value``/``key: value`` secret assignments, well-known
  prefixed API tokens, AWS access key IDs, URL userinfo passwords and email
  addresses.  Returns a ``TextRedaction``.
- ``redact_record(record)`` applies the same rules to every string in a
  JSON-like mapping, recursively.  Values under sensitive keys (for example
  ``password`` or ``authorization``) are replaced entirely.  Keys are returned
  in sorted order.  Returns a ``RecordRedaction``.
- ``redact_records(records)`` applies ``redact_record`` to each item of a list
  or tuple, preserving order.
- ``redact_json_line(line)`` parses one JSON object from a log line, redacts
  it and returns a canonical single-line JSON string.

Errors: a value of the wrong Python type raises ``TypeError``.  A value of the
right type that cannot be redacted (empty or malformed JSON, non-finite floats,
over-deep nesting, colliding keys after redaction) raises ``RedactionError``,
which subclasses ``ValueError``.  Redaction is pure: inputs are never mutated.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 64

JSONValue: TypeAlias = (
    "None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]"
)


class RedactionError(ValueError):
    """Raised when a well-typed value cannot be redacted or serialized safely."""


@dataclass(frozen=True)
class RedactionRule:
    """A named regular-expression substitution applied to text."""

    name: str
    pattern: re.Pattern[str]
    replacement: str


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: the redacted text and the sorted names of rules that fired."""

    text: str
    rules: tuple[str, ...]


@dataclass(frozen=True)
class RecordRedaction:
    """Result of ``redact_record``: the redacted record and the sorted names of rules that fired."""

    record: dict[str, JSONValue]
    rules: tuple[str, ...]


_TEXT_RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        "bearer_token",
        re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}"),
        r"\1 " + REDACTED,
    ),
    RedactionRule(
        "url_userinfo",
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@"),
        r"\1" + REDACTED + "@",
    ),
    RedactionRule(
        "aws_access_key_id",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        REDACTED,
    ),
    RedactionRule(
        "prefixed_token",
        re.compile(r"\b(?:sk|pk|ghp|gho|ghs|ghu|xox[abprs])[-_][A-Za-z0-9_-]{8,}"),
        REDACTED,
    ),
    RedactionRule(
        "credential_assignment",
        re.compile(
            r"(?i)(api[_-]?key|apikey|access[_-]?token|refresh[_-]?token"
            r"|client[_-]?secret|private[_-]?key|password|passwd|secret|token)"
            r"(\"?\s*[=:]\s*)([\"']?)[^\s\"',;&]+"
        ),
        r"\1\2\3" + REDACTED,
    ),
    RedactionRule(
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED_EMAIL,
    ),
)

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "authorization",
        "client_secret",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "secret",
        "token",
    }
)


def _check_text(value: object, argument: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{argument} must be str, not {type(value).__name__}")
    return value


def _redact_str(text: str, fired: set[str]) -> str:
    for rule in _TEXT_RULES:
        text, count = rule.pattern.subn(rule.replacement, text)
        if count:
            fired.add(rule.name)
    return text


def redact_text(text: str) -> TextRedaction:
    """Redact secrets and email addresses in ``text``."""
    _check_text(text, "text")
    fired: set[str] = set()
    redacted = _redact_str(text, fired)
    return TextRedaction(redacted, tuple(sorted(fired)))


def _is_sensitive_key(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in _SENSITIVE_KEYS


def _redact_value(value: object, fired: set[str], depth: int) -> JSONValue:
    if depth > MAX_DEPTH:
        raise RedactionError(f"record nesting exceeds {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RedactionError("non-finite float cannot be serialized as JSON")
        return value
    if isinstance(value, str):
        return _redact_str(value, fired)
    if isinstance(value, Mapping):
        return _redact_mapping(value, fired, depth + 1)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, fired, depth + 1) for item in value]
    raise TypeError(f"unsupported value type in record: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], fired: set[str], depth: int) -> dict[str, JSONValue]:
    out: dict[str, JSONValue] = {}
    for raw_key in record:
        if not isinstance(raw_key, str):
            raise TypeError(f"record keys must be str, not {type(raw_key).__name__}")
    for raw_key in sorted(record):
        key = _redact_str(raw_key, fired)
        if _is_sensitive_key(raw_key):
            fired.add("sensitive_key")
            value: JSONValue = REDACTED
        else:
            value = _redact_value(record[raw_key], fired, depth)
        if key in out:
            raise RedactionError("two keys collide after redaction")
        out[key] = value
    return out


def redact_record(record: Mapping[str, object]) -> RecordRedaction:
    """Redact a JSON-like mapping recursively; the input is not modified."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    fired: set[str] = set()
    redacted = _redact_mapping(record, fired, 1)
    return RecordRedaction(redacted, tuple(sorted(fired)))


def redact_records(records: Sequence[Mapping[str, object]]) -> list[RecordRedaction]:
    """Redact each record of a list or tuple, keeping the original order."""
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be list or tuple, not {type(records).__name__}")
    return [redact_record(item) for item in records]


def _reject_constant(name: str) -> None:
    raise RedactionError(f"non-standard JSON constant {name} is not allowed")


def redact_json_line(line: str) -> str:
    """Parse one JSON object line, redact it, and return canonical single-line JSON."""
    _check_text(line, "line")
    if not line.strip():
        raise RedactionError("log line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except RedactionError:
        raise
    except (ValueError, RecursionError) as exc:
        raise RedactionError("log line is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise RedactionError("log line must be a JSON object")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), allow_nan=False)

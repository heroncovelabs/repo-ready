"""Redact bearer tokens, API keys, and credentials from structured log records.

Variant d29a-178 of the ``log_redact`` utility.

- ``redact_text(text)`` applies the regex rules in ``RULES`` to one string.
  Rules run in a fixed order, so the same input always gives the same output.
- ``redact_record(record)`` walks a JSON-style mapping (dicts, lists, scalars).
  Values under secret-named keys (``password``, ``api_key``, ``authorization``,
  ...) are replaced whole; every other string is passed through ``redact_text``.
  Keys are sorted in the result, so output does not depend on insertion order.
- ``redact_json_line(line)`` parses one JSON object line, redacts it, and
  returns it re-serialised with sorted keys and compact separators.

Invalid input raises ``LogRedactError`` (a ``ValueError``). Only the Python
standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

__all__ = [
    "MAX_DEPTH",
    "RULES",
    "SECRET_KEYS",
    "LogRedactError",
    "RedactionRule",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final = "[REDACTED]"
MAX_DEPTH: Final = 32

# Keys (compared lower-cased, with '-' turned into '_') whose values are always replaced.
SECRET_KEYS: Final = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "cookie",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "session_token",
        "token",
        "x_api_key",
    }
)

_NOT_REDACTED = r"(?!\[REDACTED)"


@dataclass(frozen=True)
class RedactionRule:
    """One named regex and the replacement text for its matches."""

    name: str
    pattern: re.Pattern[str]
    replacement: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the sorted names of the rules that changed something."""

    record: dict[str, object]
    rules_applied: tuple[str, ...]


class LogRedactError(ValueError):
    """Raised for wrong argument types, malformed JSON, non-finite numbers, or too-deep records."""


RULES: Final[tuple[RedactionRule, ...]] = (
    RedactionRule(
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]+"),
        "Bearer " + REDACTED,
    ),
    RedactionRule(
        "token_prefix",
        re.compile(r"\b(?:sk|pk|ghp|gho|ghs|xox[abprs])[-_][A-Za-z0-9_-]{12,}"),
        REDACTED,
    ),
    RedactionRule(
        "api_key_assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|x-api-key|access[_-]?token)"
            r"(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|" + _NOT_REDACTED + r"[^\s,;&\"']+)"
        ),
        r"\1\2" + REDACTED,
    ),
    RedactionRule(
        "credential_assignment",
        re.compile(
            r"(?i)\b(password|passwd|pwd|secret|client_secret)"
            r"(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|" + _NOT_REDACTED + r"[^\s,;&\"']+)"
        ),
        r"\1\2" + REDACTED,
    ),
    RedactionRule(
        "email_address",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "[REDACTED_EMAIL]",
    ),
)

_SCALAR_TYPES = (str, bool, int, float, type(None))


def _check_text(value: object, argument: str) -> str:
    if not isinstance(value, str):
        raise LogRedactError(f"{argument} must be a str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Apply every rule in ``RULES`` to ``text`` and return the result."""
    return _redact_text(_check_text(text, "text"))[0]


def _redact_text(text: str) -> tuple[str, list[str]]:
    applied: list[str] = []
    for rule in RULES:
        new, count = rule.pattern.subn(rule.replacement, text)
        if count:
            applied.append(rule.name)
            text = new
    return text, applied


def _key_name(key: object) -> str:
    if not isinstance(key, str):
        raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
    return key.lower().replace("-", "_")


def _walk(value: object, depth: int, active: set[int], applied: set[str]) -> object:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    if isinstance(value, str):
        text, names = _redact_text(value)
        applied.update(names)
        return text
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record contains a non-finite float")
        return value
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in active:
            raise LogRedactError("record contains a reference cycle")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                return _walk_mapping(value, depth, active, applied)
            return [_walk(item, depth + 1, active, applied) for item in value]
        finally:
            active.discard(id(value))
    raise LogRedactError(f"unsupported value type {type(value).__name__}")


def _walk_mapping(record: Mapping[object, object], depth: int, active: set[int], applied: set[str]) -> dict[str, object]:
    keys = [(_key_name(key), key) for key in record]
    keys.sort(key=lambda pair: (pair[0], str(pair[1])))
    out: dict[str, object] = {}
    for name, original in keys:
        item = record[original]
        if name in SECRET_KEYS and item is not None:
            applied.add("secret_key")
            out[str(original)] = REDACTED
        else:
            out[str(original)] = _walk(item, depth + 1, active, applied)
    return out


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Return a redacted copy of a JSON-style ``record`` with sorted keys.

    ``record`` must be a mapping with str keys. Values may be str, bool, int,
    finite float, None, or nested lists/tuples/mappings of those.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, not {type(record).__name__}")
    applied: set[str] = set()
    out = _walk_mapping(record, 0, {id(record)}, applied)
    return RedactionResult(record=out, rules_applied=tuple(sorted(applied)))


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"JSON constant {name} is not allowed")


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return it with sorted keys and compact separators."""
    text = _check_text(line, "line")
    if not text.strip():
        raise LogRedactError("line must contain a JSON object, not be empty")
    try:
        parsed = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON line: {exc.__class__.__name__}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON line must hold an object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

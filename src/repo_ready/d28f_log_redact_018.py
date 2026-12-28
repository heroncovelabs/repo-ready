"""Redact secrets from structured JSON log records (variant d28f-018).

``redact_record(record)`` walks a JSON-compatible mapping and returns a
redacted copy together with a report of what was replaced:

- values under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ...) are replaced wholesale, whatever their type;
- inside all other strings, credentials embedded in URLs, bearer tokens,
  well-known API key shapes, ``key=value`` credential pairs and email
  addresses are replaced in place.

``redact_json_line(line)`` does the same for one JSON log line and serialises
the result with sorted keys. Output is deterministic: mappings are traversed
in sorted key order and string rules always apply in the same order.
Redacting already-redacted output changes nothing. Error messages name the
offending path, never the offending value. Only the standard library is used.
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
    "SENSITIVE_KEY",
    "LogRedactError",
    "Redaction",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
_DEPTH_LIMIT = 256

SENSITIVE_KEY = "sensitive-key"

# Endings of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
_SECRET_KEY_SUFFIXES = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

# (rule, pattern) applied in order to every non-secret string; the ``secret`` group is replaced.
_STRING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<secret>[^\s/@]+)@", re.IGNORECASE)),
    ("bearer-token", re.compile(r"\bBearer\s+(?P<secret>[A-Za-z0-9._~+/-]+=*)")),
    (
        "api-key",
        re.compile(
            r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16}|gh[oprsu]_[A-Za-z0-9]{36,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,})\b"
        ),
    ),
    (
        "credential-pair",
        re.compile(
            r"(?<![\w-])(?:password|passwd|pwd|secret|token|api[_-]?key)\s*[:=]\s*(?P<secret>[^\s,;&\"']+)",
            re.IGNORECASE,
        ),
    ),
    ("email", re.compile(r"(?P<secret>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)")),
)

PathPart = str | int


class LogRedactError(ValueError):
    """Raised for invalid policies and malformed log records."""


@dataclass(frozen=True)
class Redaction:
    """``count`` replacements made by ``rule`` in the value at ``path`` (keys and list indices)."""

    path: tuple[PathPart, ...]
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionPolicy:
    """``extra_keys`` are additional key names (compared compacted) whose values are always redacted."""

    extra_keys: frozenset[str] = frozenset()
    placeholder: str = REDACTED
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.extra_keys, frozenset) or not all(
            isinstance(key, str) and _compact(key) for key in self.extra_keys
        ):
            raise LogRedactError("extra_keys must be a frozenset of non-empty key names")
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= _DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {_DEPTH_LIMIT}")

    def is_sensitive_key(self, key: str) -> bool:
        compact = _compact(key)
        return compact.endswith(_SECRET_KEY_SUFFIXES) or any(compact == _compact(k) for k in self.extra_keys)


@dataclass(frozen=True)
class RedactionResult:
    """The redacted copy of a record (keys sorted) and the redactions made, in traversal order."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_record(record: Mapping[str, object], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted copy of a JSON-compatible ``record``."""
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    policy = RedactionPolicy() if policy is None else policy
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    hits: list[Redaction] = []
    redacted = _walk(record, (), 1, policy, hits)
    return RedactionResult(redacted, tuple(hits))  # type: ignore[arg-type]


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON log line and return it as compact JSON with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except RecursionError:
        raise LogRedactError("line is nested too deeply") from None
    except ValueError:
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _walk(
    value: object, path: tuple[PathPart, ...], depth: int, policy: RedactionPolicy, hits: list[Redaction]
) -> object:
    if isinstance(value, Mapping | list | tuple) and depth > policy.max_depth:
        raise LogRedactError(f"{_where(path)} exceeds max_depth {policy.max_depth}")
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise LogRedactError(f"{_where(path)} has a non-string key")
        redacted: dict[str, object] = {}
        for key in sorted(value):
            child_path = (*path, key)
            if policy.is_sensitive_key(key):
                _walk(value[key], child_path, depth + 1, policy, [])  # validate only; the value is dropped
                if value[key] != policy.placeholder:
                    hits.append(Redaction(child_path, SENSITIVE_KEY, 1))
                redacted[key] = policy.placeholder
            else:
                redacted[key] = _walk(value[key], child_path, depth + 1, policy, hits)
        return redacted
    if isinstance(value, list | tuple):
        return [_walk(item, (*path, index), depth + 1, policy, hits) for index, item in enumerate(value)]
    if isinstance(value, str):
        return _redact_text(value, path, policy.placeholder, hits)
    if isinstance(value, float) and not math.isfinite(value):
        raise LogRedactError(f"{_where(path)} is not a finite number")
    if value is None or isinstance(value, bool | int | float):
        return value
    raise LogRedactError(f"{_where(path)} has unsupported type {type(value).__name__}")


def _redact_text(text: str, path: tuple[PathPart, ...], placeholder: str, hits: list[Redaction]) -> str:
    for rule, pattern in _STRING_RULES:
        pieces: list[str] = []
        cursor = count = 0
        for match in pattern.finditer(text):
            start, end = match.span("secret")
            if text[start:end] == placeholder:
                continue
            pieces += (text[cursor:start], placeholder)
            cursor = end
            count += 1
        if count:
            pieces.append(text[cursor:])
            text = "".join(pieces)
            hits.append(Redaction(path, rule, count))
    return text


def _compact(key: str) -> str:
    return "".join(char for char in key.lower() if char.isalnum())


def _where(path: tuple[PathPart, ...]) -> str:
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise LogRedactError("line has duplicate keys")
    return record


def _reject_constant(name: str) -> object:
    raise LogRedactError("line contains a non-finite number")

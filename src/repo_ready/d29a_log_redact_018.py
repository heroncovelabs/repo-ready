"""Deterministic redaction of secrets and personal identifiers in JSON log records.

Public API:

- ``redact_text(text)`` redacts secrets inside a single string and returns the
  new string.
- ``redact_record(record)`` walks a JSON-like mapping (dict/list/str/int/float/
  bool/None values, tuples accepted as lists) and returns a ``RedactionResult``
  holding a redacted copy plus the sorted ``RedactionHit`` list.
- ``redact_json_line(line)`` parses one JSON object from text, redacts it and
  returns the compact JSON text (keys keep their original order).

Redacted material:

- bearer tokens (``Bearer <token>``) and tokens in ``Authorization`` headers;
- API keys, passwords, secrets and similar ``name=value`` / ``"name": "value"``
  assignments, and secret-named mapping keys whose string value is replaced
  wholesale;
- well-known key shapes (AWS access key ids, GitHub, Slack and OpenAI-style tokens);
- credentials embedded in URLs (``scheme://user:password@host``);
- email addresses.

Only the Python standard library is used. Output is fully deterministic: the
same input always produces the same text, hits are sorted by path and rule.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "REDACTED",
    "REDACTED_EMAIL",
    "LogRedactError",
    "RedactionHit",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final = "[REDACTED]"
REDACTED_EMAIL: Final = "[REDACTED_EMAIL]"
DEFAULT_MAX_DEPTH: Final = 32

_SENSITIVE_KEY_RULE: Final = "sensitive-key"

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a value as secret.
_SENSITIVE_KEY_FRAGMENTS: Final = (
    "accesskey",
    "accesstoken",
    "apikey",
    "authorization",
    "authtoken",
    "bearer",
    "credential",
    "idtoken",
    "passwd",
    "password",
    "privatekey",
    "refreshtoken",
    "secret",
    "sessiontoken",
)

_URL_CREDENTIALS = re.compile(r"\b(?P<scheme>[a-z][a-z0-9+.-]*://)(?P<user>[^\s/:@]+):(?P<password>[^\s/@]+)@", re.IGNORECASE)
_BEARER = re.compile(r"(?<![A-Za-z0-9])(?P<scheme>bearer)(?P<space>\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<key>(?:(?:access|auth|id|refresh|session|api)[_-]?token|api[_-]?key|x-api-key|client[_-]?secret"
    r"|private[_-]?key|secret|password|passwd))"
    r"(?P<sep>[\"']?\s*[:=]\s*[\"']?)"
    r"(?!\[REDACTED\])[^\s\"',;&}\]]+",
    re.IGNORECASE,
)
_TOKEN_SHAPES: Final = (
    re.compile(r"\b(?:AK|AS)IA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
)
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a record or JSON line is malformed or cannot be redacted safely."""


@dataclass(frozen=True, order=True)
class RedactionHit:
    """One rule applied at one location: ``count`` replacements of ``rule`` at ``path``."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """Redacted copy of a record together with the sorted list of redactions made."""

    record: dict[str, object]
    hits: tuple[RedactionHit, ...] = field(default=())


def _redact_string(text: str, path: str, counts: dict[tuple[str, str], int]) -> str:
    def apply(rule: str, pattern: re.Pattern[str], replacement) -> None:
        nonlocal text
        text, n = pattern.subn(replacement, text)
        if n:
            counts[(path, rule)] = counts.get((path, rule), 0) + n

    apply("url-credentials", _URL_CREDENTIALS, lambda m: f"{m.group('scheme')}{REDACTED}@")
    apply("bearer-token", _BEARER, lambda m: f"{m.group('scheme')}{m.group('space')}{REDACTED}")
    apply("credential-assignment", _ASSIGNMENT, lambda m: f"{m.group('key')}{m.group('sep')}{REDACTED}")
    for shape in _TOKEN_SHAPES:
        apply("token-shape", shape, REDACTED)
    apply("email-address", _EMAIL, REDACTED_EMAIL)
    return text


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, credentials, token shapes and emails redacted.

    Redaction is idempotent: redacting an already redacted text changes nothing.
    """
    _check_text(text, "text")
    return _redact_string(text, "$", {})


def _is_sensitive_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _check_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    return max_depth


class _Walker:
    def __init__(self, max_depth: int) -> None:
        self.max_depth = max_depth
        self.counts: dict[tuple[str, str], int] = {}
        self.active: set[int] = set()

    def walk(self, value: object, path: str, depth: int) -> object:
        if value is None or isinstance(value, bool) or isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"{path}: non-finite float is not valid JSON")
            return value
        if isinstance(value, str):
            return _redact_string(value, path, self.counts)
        if depth >= self.max_depth:
            raise LogRedactError(f"{path}: nesting deeper than max_depth={self.max_depth}")
        if isinstance(value, Mapping):
            return self._walk_mapping(value, path, depth)
        if isinstance(value, (list, tuple)):
            return self._walk_sequence(value, path, depth)
        raise TypeError(f"{path}: unsupported value type {type(value).__name__}")

    def _enter(self, value: object, path: str) -> int:
        ident = id(value)
        if ident in self.active:
            raise LogRedactError(f"{path}: circular reference")
        self.active.add(ident)
        return ident

    def _walk_mapping(self, value: Mapping[object, object], path: str, depth: int) -> dict[str, object]:
        ident = self._enter(value, path)
        out: dict[str, object] = {}
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{path}: mapping keys must be str, not {type(key).__name__}")
                child = f"{path}.{key}"
                new_key = _redact_string(key, child, self.counts)
                if new_key in out:
                    raise LogRedactError(f"{child}: key collides with another key after redaction")
                if _is_sensitive_key(key) and isinstance(item, str) and item != "":
                    self.counts[(child, _SENSITIVE_KEY_RULE)] = self.counts.get((child, _SENSITIVE_KEY_RULE), 0) + 1
                    out[new_key] = REDACTED
                else:
                    out[new_key] = self.walk(item, child, depth + 1)
        finally:
            self.active.discard(ident)
        return out

    def _walk_sequence(self, value: list[object] | tuple[object, ...], path: str, depth: int) -> list[object]:
        ident = self._enter(value, path)
        try:
            return [self.walk(item, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        finally:
            self.active.discard(ident)

    def hits(self) -> tuple[RedactionHit, ...]:
        return tuple(sorted(RedactionHit(path, rule, count) for (path, rule), count in self.counts.items()))


def redact_record(record: Mapping[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Redact a JSON-like log record and report what was changed.

    ``record`` must be a mapping with str keys. Values may be None, bool, int,
    finite float, str, list/tuple or nested mappings. Anything else raises
    ``TypeError``; non-finite floats, circular references and nesting deeper
    than ``max_depth`` raise ``LogRedactError``. The input is never mutated.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    limit = _check_max_depth(max_depth)
    walker = _Walker(limit)
    redacted = walker.walk(record, "$", 0)
    assert isinstance(redacted, dict)
    return RedactionResult(record=redacted, hits=walker.hits())


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"JSON constant {name} is not valid JSON")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, item in pairs:
        if key in out:
            raise LogRedactError(f"duplicate JSON key {key!r}")
        out[key] = item
    return out


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Parse one JSON object from ``line``, redact it and return compact JSON text.

    Invalid JSON, a top-level value that is not an object, duplicate keys and
    non-finite numbers raise ``LogRedactError``.
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(
            line,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"top-level JSON value must be an object, not {type(parsed).__name__}")
    result = redact_record(parsed, max_depth=max_depth)
    return json.dumps(result.record, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

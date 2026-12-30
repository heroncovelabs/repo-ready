"""Redact secrets from structured JSON log records (variant d30a-238).

``redact_record`` walks a JSON-compatible log record and returns a redacted
copy together with the JSON Pointer (RFC 6901) of every value it changed:

- values stored under a sensitive key (``password``, ``authorization``,
  ``api_key`` ...) are replaced wholesale, whatever their type;
- inside every other string value, bearer tokens, ``key=value`` credentials,
  credentials embedded in URLs, JSON Web Tokens, well-known API key formats
  and email addresses are replaced in place.

Objects are rebuilt with their keys in sorted order and traversed in that
order, so the same input always yields an identical result.  Input that is
not plain JSON data (non-string keys, tuples, NaN, excessive nesting ...)
raises ``LogRedactError``; error messages name the offending path, never the
value, so secrets cannot leak through them.  ``redact_json_line`` applies the
same redaction to a single serialized JSON log line.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 256

DEFAULT_SENSITIVE_KEYS = (
    "access_key",
    "access_token",
    "api_key",
    "apikey",
    "authorization",
    "client_secret",
    "cookie",
    "credentials",
    "passwd",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "set_cookie",
    "token",
)

_KEY_NAME = re.compile(r"[a-z0-9_]+")

# Applied in order; earlier patterns consume text later ones would misread
# (``user:pass@host`` must not be reported as an email address).
_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("url_credentials", re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@"), r"\1{p}@"),
    ("bearer", re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*"), r"\1 {p}"),
    (
        "key_value",
        re.compile(
            r"(?i)\b(password|passwd|pwd|secret|token|api[_\-]?key|access[_\-]?key|client[_\-]?secret)"
            r"(\s*[=:]\s*[\"']?)[^\s&,;\"']+"
        ),
        r"\1\2{p}",
    ),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"), "{p}"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "{p}"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"), "{p}"),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"), "{p}"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b"), "{p}"),
)

PATTERN_NAMES = tuple(name for name, _, _ in _TEXT_PATTERNS)


class LogRedactError(ValueError):
    """Raised when a policy, record or log line is malformed."""


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionPolicy:
    """What to redact and how.

    ``sensitive_keys`` are matched case-insensitively, treating ``-`` and
    ``_`` alike.  ``placeholder`` replaces every redacted value or fragment.
    """

    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = DEFAULT_PLACEHOLDER
    max_depth: int = DEFAULT_MAX_DEPTH
    _normalized_keys: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        normalized = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str):
                raise LogRedactError("sensitive_keys must be a tuple of strings")
            name = _normalize_key(key)
            if key != key.strip() or not _KEY_NAME.fullmatch(name):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
            normalized.add(name)
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if any(not ch.isprintable() for ch in self.placeholder):
            raise LogRedactError("placeholder must not contain control characters")
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer between 1 and {MAX_DEPTH_LIMIT}")
        object.__setattr__(self, "_normalized_keys", frozenset(normalized))

    def is_sensitive(self, key: str) -> bool:
        return _normalize_key(key) in self._normalized_keys


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the JSON Pointers of changed values, in traversal order."""

    record: dict[str, Any]
    redacted_paths: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redacted_paths)


def _resolve_policy(policy: RedactionPolicy | None) -> RedactionPolicy:
    if policy is None:
        return RedactionPolicy()
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy or None")
    return policy


def redact_text(text: str, policy: RedactionPolicy | None = None) -> str:
    """Return ``text`` with every secret pattern replaced by the placeholder."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    policy = _resolve_policy(policy)
    replacement_text = policy.placeholder.replace("\\", "\\\\")
    for _, pattern, template in _TEXT_PATTERNS:
        text = pattern.sub(template.format(p=replacement_text), text)
    return text


def _pointer(parts: tuple[str, ...]) -> str:
    return "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in parts)


def _validate(value: Any, parts: tuple[str, ...], depth: int, max_depth: int) -> None:
    if isinstance(value, (dict, list)) and depth > max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {max_depth} at {_pointer(parts)!r}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_pointer(parts)!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate(item, parts + (str(index),), depth + 1, max_depth)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key at {_pointer(parts)!r}")
            _validate(item, parts + (key,), depth + 1, max_depth)
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {_pointer(parts)!r}")


def _redact(value: Any, parts: tuple[str, ...], policy: RedactionPolicy, paths: list[str]) -> Any:
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            child = parts + (key,)
            if policy.is_sensitive(key):
                result[key] = policy.placeholder
                paths.append(_pointer(child))
            else:
                result[key] = _redact(value[key], child, policy, paths)
        return result
    if isinstance(value, list):
        return [_redact(item, parts + (str(i),), policy, paths) for i, item in enumerate(value)]
    if isinstance(value, str):
        redacted = redact_text(value, policy)
        if redacted != value:
            paths.append(_pointer(parts))
        return redacted
    return value


def redact_record(record: Mapping[str, Any], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted, key-sorted deep copy of a JSON log record.

    The input is validated in full before anything is redacted and is never
    modified.
    """
    policy = _resolve_policy(policy)
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object (dict)")
    _validate(record, (), 1, policy.max_depth)
    paths: list[str] = []
    redacted = _redact(record, (), policy, paths)
    return RedactionResult(record=redacted, redacted_paths=tuple(paths))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("duplicate key in log line")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} in log line")


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one serialized JSON log line and return canonical JSON.

    The line must hold exactly one JSON object with no line breaks; output
    uses sorted keys and compact separators so it is byte-for-byte stable.
    """
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        parsed = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"line is not valid JSON (column {exc.colno})") from None
    except RecursionError:
        raise LogRedactError("line is nested too deeply") from None
    if not isinstance(parsed, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(parsed, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

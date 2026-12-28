"""Redact secrets from structured JSON log records (variant d28f-188).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted copy of the record:

- values stored under sensitive keys (``password``, ``api_key``,
  ``Authorization``, ...) are replaced wholesale, whatever their type;
- inside every other string, bearer tokens, well-known API key shapes, URL
  credentials, ``key=value`` credential assignments and email addresses are
  replaced in place.

``redact_text`` applies the string rules to a single string and
``redact_json_line`` handles one serialized JSON log line. Output is fully
deterministic: object keys are sorted, rules run in a fixed order and redacted
paths are reported sorted. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "access_key",
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "client_secret",
        "cookie",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "set_cookie",
        "token",
    }
)
_MAX_DEPTH_LIMIT = 1000

_URL_CREDENTIALS = re.compile(r"(?P<keep>\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+(?=@)", re.IGNORECASE)
_BEARER = re.compile(r"(?P<keep>\bbearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?P<keep>\b(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)[\"']?\s*[:=]\s*[\"']?)"
    r"(?!bearer\s)[^\s,;&\"'}]+",
    re.IGNORECASE,
)
_AWS_ACCESS_KEY = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_PREFIXED_API_KEY = re.compile(r"\b(?:(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{8,}|gh[oprsu]_[A-Za-z0-9]{20,})\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# Applied in this order; a pattern's ``keep`` group survives redaction.
_TEXT_RULES: tuple[re.Pattern[str], ...] = (
    _URL_CREDENTIALS,
    _BEARER,
    _CREDENTIAL_ASSIGNMENT,
    _AWS_ACCESS_KEY,
    _PREFIXED_API_KEY,
    _EMAIL,
)


class LogRedactError(ValueError):
    """Raised for an invalid policy or a malformed log record."""


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionPolicy:
    """How values are redacted: the replacement text, secret key names and nesting limit."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-empty string")
        if any(char in self.placeholder for char in "\r\n"):
            raise LogRedactError("placeholder must be a single line")
        if isinstance(self.sensitive_keys, str) or not isinstance(self.sensitive_keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        keys = tuple(self.sensitive_keys)
        if not all(isinstance(key, str) and key.strip() for key in keys):
            raise LogRedactError("sensitive_keys must contain only non-empty strings")
        object.__setattr__(self, "sensitive_keys", frozenset(_normalize_key(key) for key in keys))
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= _MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {_MAX_DEPTH_LIMIT}")

    def is_sensitive(self, key: str) -> bool:
        return _normalize_key(key) in self.sensitive_keys


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record, the number of redactions made and the sorted paths they touched."""

    record: dict[str, Any]
    redaction_count: int
    redacted_paths: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return self.redaction_count > 0


def _resolve_policy(policy: RedactionPolicy | None) -> RedactionPolicy:
    if policy is None:
        return RedactionPolicy()
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy or None")
    return policy


def _substitute(pattern: re.Pattern[str], text: str, placeholder: str) -> tuple[str, int]:
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        keep = match.groupdict().get("keep") or ""
        replacement = keep + placeholder
        if replacement != match.group(0):
            count += 1
        return replacement

    return pattern.sub(replace, text), count


def redact_text(text: str, policy: RedactionPolicy | None = None) -> tuple[str, int]:
    """Return ``text`` with secrets replaced and the number of replacements made."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, not {type(text).__name__}")
    placeholder = _resolve_policy(policy).placeholder
    total = 0
    for pattern in _TEXT_RULES:
        text, count = _substitute(pattern, text, placeholder)
        total += count
    return text, total


def _walk(value: Any, path: str, depth: int, policy: RedactionPolicy, hit: Callable[[str, int], None]) -> Any:
    if depth > policy.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {policy.max_depth} at {path}")
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"object keys must be strings, got {type(key).__name__} at {path}")
        redacted: dict[str, Any] = {}
        for key in sorted(value):
            child_path = f"{path}.{key}"
            if policy.is_sensitive(key):
                redacted[key] = policy.placeholder
                hit(child_path, 1)
            else:
                redacted[key] = _walk(value[key], child_path, depth + 1, policy, hit)
        return redacted
    if isinstance(value, list):
        return [_walk(item, f"{path}[{index}]", depth + 1, policy, hit) for index, item in enumerate(value)]
    if isinstance(value, str):
        text, count = redact_text(value, policy)
        if count:
            hit(path, count)
        return text
    if isinstance(value, float) and not math.isfinite(value):
        raise LogRedactError(f"non-finite number at {path} is not valid JSON")
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path}")


def redact_record(record: dict[str, Any], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted, key-sorted copy of a JSON log ``record``; the input is not modified."""
    if not isinstance(record, dict):
        raise LogRedactError(f"record must be a JSON object, not {type(record).__name__}")
    policy = _resolve_policy(policy)
    paths: set[str] = set()
    total = 0

    def hit(path: str, count: int) -> None:
        nonlocal total
        paths.add(path)
        total += count

    redacted = _walk(record, "$", 1, policy, hit)
    return RedactionResult(record=redacted, redaction_count=total, redacted_paths=tuple(sorted(paths)))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Parse one JSON log line, redact it and serialize it back compactly with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, not {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise LogRedactError(f"line is not valid JSON: {error.msg}") from error
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-standard JSON constant {name}")

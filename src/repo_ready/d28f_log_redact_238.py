"""Redact secrets from structured JSON log records (variant d28f-238).

``redact_record`` walks one decoded JSON log record and returns a
``RedactionResult`` holding a redacted copy plus the JSON paths that changed:

- values stored under sensitive keys (``password``, ``authorization``,
  ``api_key``, ...) are replaced wholesale, whatever their type;
- inside every other string, bearer tokens, well-known API key formats,
  ``key=value`` credentials, URL user-info and email addresses are masked.

Output mappings are rebuilt with sorted keys and the reported paths are
sorted, so the same input always yields an identical result.  Records that
are not JSON objects, hold non-JSON values or nest too deeply raise
``LogRedactError``; its message names the offending path, never the value.
``redact_json_line`` applies the same rules to one serialized JSON line.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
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

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]

_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*")
_API_KEYS = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
)
_KEY_VALUE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)(\s*[=:]\s*)[^\s,;&\"']+"
)
_URL_USERINFO = re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class LogRedactError(ValueError):
    """Raised when a log record or policy is malformed."""


@dataclass(frozen=True)
class RedactionPolicy:
    """Settings controlling what is redacted and how."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = field(default=DEFAULT_SENSITIVE_KEYS)
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if not isinstance(self.sensitive_keys, frozenset) or not all(
            isinstance(key, str) and key for key in self.sensitive_keys
        ):
            raise LogRedactError("sensitive_keys must be a frozenset of non-empty strings")
        normalized = frozenset(_normalize_key(key) for key in self.sensitive_keys)
        object.__setattr__(self, "sensitive_keys", normalized)
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if self.max_depth < 1:
            raise LogRedactError("max_depth must be at least 1")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the sorted JSON paths whose values changed."""

    record: dict[str, JsonValue]
    redacted_paths: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redacted_paths)


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> str:
    """Mask secret-looking substrings of ``text``."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    if not isinstance(placeholder, str) or not placeholder:
        raise LogRedactError("placeholder must be a non-empty string")
    text = _URL_USERINFO.sub(f"{placeholder}@", text)
    text = _BEARER.sub(lambda m: f"{m.group(1)} {placeholder}", text)
    for pattern in _API_KEYS:
        text = pattern.sub(placeholder, text)
    text = _KEY_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}{placeholder}", text)
    return _EMAIL.sub(placeholder, text)


def redact_record(
    record: Mapping[str, JsonValue], policy: RedactionPolicy | None = None
) -> RedactionResult:
    """Return a redacted, key-sorted copy of one JSON log record."""
    policy = policy if policy is not None else RedactionPolicy()
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    paths: list[str] = []
    redacted = _redact_value(record, "$", 0, policy, paths)
    return RedactionResult(redacted, tuple(sorted(paths)))  # type: ignore[arg-type]


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one serialized JSON log line and re-serialize it canonically."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except ValueError as exc:
        raise LogRedactError("line is not valid JSON") from exc
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _redact_value(
    value: object, path: str, depth: int, policy: RedactionPolicy, paths: list[str]
) -> JsonValue:
    if depth > policy.max_depth:
        raise LogRedactError(f"{path} exceeds max_depth {policy.max_depth}")
    if value is None or isinstance(value, (bool, int)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{path} is not a finite number")
        return value
    if isinstance(value, str):
        redacted = redact_text(value, policy.placeholder)
        if redacted != value:
            paths.append(path)
        return redacted
    if isinstance(value, (list, tuple)):
        return [
            _redact_value(item, f"{path}[{index}]", depth + 1, policy, paths)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"{path} has a non-string key")
        result: dict[str, JsonValue] = {}
        for key in sorted(value):
            child_path = f"{path}.{key}"
            if _normalize_key(key) in policy.sensitive_keys:
                result[key] = policy.placeholder
                paths.append(child_path)
            else:
                result[key] = _redact_value(value[key], child_path, depth + 1, policy, paths)
        return result
    raise LogRedactError(f"{path} has unsupported type {type(value).__name__}")


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _reject_constant(name: str) -> float:
    raise ValueError(f"unsupported constant {name}")

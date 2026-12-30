"""Redact secrets from structured JSON log records (variant d30b-078).

``redact_record`` walks one decoded log record and returns a copy in which:

- the value of every *sensitive key* (``password``, ``api_key``,
  ``authorization`` ... or any key ending in ``_<sensitive key>``, compared
  case-insensitively with ``-`` treated as ``_``) is replaced by the
  placeholder, whatever its type;
- inside every other string value, bearer tokens, well-known API key formats,
  ``key=value`` credential assignments, URL user-info credentials and email
  addresses are replaced by the placeholder.

``redact_json_line`` does the same for one serialized JSON log line and
re-serializes the result with sorted keys and compact separators.

Output is deterministic: object keys are emitted in sorted order, patterns are
applied in a fixed order, and redacted locations are reported as RFC 6901 JSON
Pointers in traversal order.  Anything that is not a JSON-compatible record
(non-string keys, non-finite floats, unsupported types, excessive nesting,
duplicate keys, multi-line input) raises ``LogRedactError`` whose message never
includes the offending value.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS = (
    "access_token",
    "api_key",
    "apikey",
    "auth",
    "authorization",
    "client_secret",
    "cookie",
    "credentials",
    "passwd",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "session_id",
    "token",
)
MAX_DEPTH_LIMIT = 256

JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]

_KEY_NAME = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")


class LogRedactError(ValueError):
    """Raised when a record or configuration is malformed."""


@dataclass(frozen=True)
class RedactConfig:
    """Options controlling what is redacted and how."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if not self.placeholder.isprintable():
            raise LogRedactError("placeholder must not contain control characters")
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        seen: set[str] = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str) or _KEY_NAME.fullmatch(key) is None:
                raise LogRedactError(
                    "sensitive_keys entries must be lowercase snake_case names"
                )
            if key in seen:
                raise LogRedactError("sensitive_keys must not contain duplicates")
            seen.add(key)
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer from 1 to {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and where redactions were made."""

    record: dict[str, JSONValue]
    redacted_paths: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        return len(self.redacted_paths)


# (pattern, replacement template); ``{p}`` is substituted with the placeholder.
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*"), r"\1 {p}"),
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), "{p}"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"), "{p}"),
    (re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"), "{p}"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), "{p}"),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@"), "{p}@"),
    (
        re.compile(
            r"(?i)\b((?:password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]\s*)"
            r"[^\s,;&\"']+"
        ),
        r"\1{p}",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
        "{p}",
    ),
)


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> tuple[str, int]:
    """Redact secret patterns inside ``text``; return the new text and match count."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    RedactConfig(placeholder=placeholder)  # validates the placeholder
    # Escape backslashes so the placeholder is inserted literally by re.subn.
    literal = placeholder.replace("\\", "\\\\")
    total = 0
    for pattern, template in _TEXT_RULES:
        text, hits = pattern.subn(template.replace("{p}", literal), text)
        total += hits
    return text, total


def redact_record(
    record: Mapping[str, object], config: RedactConfig | None = None
) -> RedactionResult:
    """Return a redacted, key-sorted copy of a decoded JSON log record."""
    if config is None:
        config = RedactConfig()
    elif not isinstance(config, RedactConfig):
        raise LogRedactError("config must be a RedactConfig")
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    paths: list[str] = []
    redacted = _redact_object(record, "", 1, config, paths)
    return RedactionResult(record=redacted, redacted_paths=tuple(paths))


def redact_json_line(line: str, config: RedactConfig | None = None) -> str:
    """Redact one serialized JSON log line and return it re-serialized."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must be a single line without line breaks")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    try:
        decoded = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except json.JSONDecodeError:
        raise LogRedactError("line is not valid JSON") from None
    except RecursionError:
        raise LogRedactError("record nesting is too deep to decode") from None
    if not isinstance(decoded, dict):
        raise LogRedactError("record must be a JSON object")
    result = redact_record(decoded, config)
    return json.dumps(
        result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise LogRedactError("record contains duplicate keys")
        obj[key] = value
    return obj


def _reject_constant(_name: str) -> object:
    raise LogRedactError("record contains a non-finite number")


def _is_sensitive_key(key: str, sensitive: tuple[str, ...]) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return any(normalized == name or normalized.endswith("_" + name) for name in sensitive)


def _pointer(parent: str, token: str) -> str:
    return parent + "/" + token.replace("~", "~0").replace("/", "~1")


def _redact_object(
    obj: Mapping[object, object],
    path: str,
    depth: int,
    config: RedactConfig,
    paths: list[str],
) -> dict[str, JSONValue]:
    if depth > config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth}")
    for key in obj:
        if not isinstance(key, str):
            raise LogRedactError("record keys must be strings")
    out: dict[str, JSONValue] = {}
    for key in sorted(obj):  # type: ignore[type-var]
        child = _pointer(path, key)
        value = obj[key]
        if _is_sensitive_key(key, config.sensitive_keys):
            _validate_value(value, depth + 1, config)
            out[key] = config.placeholder
            paths.append(child)
        else:
            out[key] = _redact_value(value, child, depth + 1, config, paths)
    return out


def _redact_value(
    value: object, path: str, depth: int, config: RedactConfig, paths: list[str]
) -> JSONValue:
    if isinstance(value, str):
        text, hits = redact_text(value, config.placeholder)
        if hits:
            paths.append(path)
        return text
    if isinstance(value, Mapping):
        return _redact_object(value, path, depth, config, paths)
    if isinstance(value, list):
        if depth > config.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth}")
        return [
            _redact_value(item, _pointer(path, str(index)), depth + 1, config, paths)
            for index, item in enumerate(value)
        ]
    return _validate_scalar(value)


def _validate_value(value: object, depth: int, config: RedactConfig) -> None:
    """Check a value that will be replaced wholesale is still valid JSON."""
    _redact_value(value, "", depth, config, [])


def _validate_scalar(value: object) -> JSONValue:
    if value is None or isinstance(value, (bool, int)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record contains a non-finite number")
        return value
    raise LogRedactError(f"unsupported value type: {type(value).__name__}")

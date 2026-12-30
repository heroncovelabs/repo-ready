"""Redact secrets from structured JSON log records (variant d30a-228).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` with a redacted copy plus the sorted paths that changed:

- values under sensitive keys (``password``, ``api_key``, ``Authorization``,
  ...) are replaced whole, whatever their type;
- inside every other string, bearer tokens, well-known API key shapes,
  ``key=value`` credential assignments, credentials embedded in URLs and email
  addresses are replaced by the mask.

``redact_json_line(line)`` does the same for one JSON-encoded log line and
re-encodes it with sorted keys. Input is validated strictly: non-string keys,
non-JSON values, non-finite floats, duplicate keys and over-deep nesting raise
``LogRedactError``. Only the Python standard library is used and output is
fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_MASK",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_MASK = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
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
)
MAX_DEPTH_LIMIT = 256

_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")

_BEARER = re.compile(r"(?i)\b(?P<prefix>bearer\s+)[A-Za-z0-9\-._~+/]+=*")
_URL_CREDENTIALS = re.compile(r"(?i)\b(?P<prefix>[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@")
_ASSIGNMENT = re.compile(
    r"(?i)\b(?P<prefix>(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|"
    r"client[_-]?secret|password|passwd|pwd)\s*[=:]\s*)[^\s,;&\"']+"
)
_API_KEYS = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class LogRedactError(ValueError):
    """Raised when a log record or redaction setting is invalid."""


@dataclass(frozen=True)
class RedactionConfig:
    """Settings for redaction; validated on construction."""

    mask: str = DEFAULT_MASK
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    redact_emails: bool = True
    max_depth: int = 32

    def __post_init__(self) -> None:
        if (
            not isinstance(self.mask, str)
            or not 1 <= len(self.mask) <= 64
            or not self.mask.isprintable()
            or not self.mask.strip()
        ):
            raise LogRedactError("mask must be 1-64 printable characters, not all spaces")
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
        if not isinstance(self.redact_emails, bool):
            raise LogRedactError("redact_emails must be a bool")
        if type(self.max_depth) is not int or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be an int between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the sorted paths (``$.a.b[0]``) whose values changed."""

    record: dict[str, Any]
    redacted_paths: tuple[str, ...] = field(default_factory=tuple)

    @property
    def count(self) -> int:
        return len(self.redacted_paths)


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _resolve_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    return config


def redact_text(text: str, config: RedactionConfig | None = None) -> str:
    """Return ``text`` with secret patterns replaced by the mask."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    config = _resolve_config(config)
    mask = config.mask
    text = _BEARER.sub(lambda m: m.group("prefix") + mask, text)
    text = _URL_CREDENTIALS.sub(lambda m: m.group("prefix") + mask + "@", text)
    text = _ASSIGNMENT.sub(lambda m: m.group("prefix") + mask, text)
    for pattern in _API_KEYS:
        text = pattern.sub(mask, text)
    if config.redact_emails:
        text = _EMAIL.sub(mask, text)
    return text


def _redact_value(value: Any, path: str, depth: int, config: RedactionConfig, sensitive: frozenset[str], changed: list[str]) -> Any:
    if depth > config.max_depth:
        raise LogRedactError(f"record nested deeper than {config.max_depth} at {path}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return value
    if isinstance(value, str):
        redacted = redact_text(value, config)
        if redacted != value:
            changed.append(path)
        return redacted
    if isinstance(value, list):
        return [_redact_value(item, f"{path}[{index}]", depth + 1, config, sensitive, changed) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path}")
            child = f"{path}.{key}"
            if _normalize_key(key) in sensitive:
                # Still validate the hidden value so malformed records never pass.
                _redact_value(item, child, depth + 1, config, sensitive, [])
                changed.append(child)
                result[key] = config.mask
            else:
                result[key] = _redact_value(item, child, depth + 1, config, sensitive, changed)
        return result
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path}")


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted copy of a JSON log record; the input is not modified."""
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    config = _resolve_config(config)
    sensitive = frozenset(_normalize_key(key) for key in config.sensitive_keys)
    changed: list[str] = []
    redacted = _redact_value(record, "$", 1, config, sensitive, changed)
    return RedactionResult(record=redacted, redacted_paths=tuple(sorted(changed)))


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and re-encode it compactly with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("record nested too deeply") from exc
    if not isinstance(record, dict):
        raise LogRedactError("log line must encode a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

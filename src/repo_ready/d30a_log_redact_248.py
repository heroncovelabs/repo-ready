"""Redact secrets from structured JSON log records (variant d30a-248).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted copy, the number of substitutions made
and the JSON Pointer (RFC 6901) of every value that changed. Two mechanisms
apply:

- values stored under a sensitive key (``password``, ``api_key``,
  ``Authorization``, ...) are replaced wholesale, whatever their type;
- every other string is scanned for bearer tokens, credentials embedded in
  URLs, ``key=value`` credentials, well-known API key shapes (AWS, GitHub,
  Slack, Stripe-style) and email addresses, and each match is replaced.

``redact_json_line(line)`` does the same for one JSON-encoded log line and
re-encodes it canonically. Output is deterministic: object keys are sorted,
paths are reported in traversal order and redaction is idempotent. Keys are
never rewritten. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "access_key",
    "access_token",
    "api_key",
    "authorization",
    "client_secret",
    "cookie",
    "passwd",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "session_id",
    "token",
)
MAX_DEPTH_LIMIT = 256

_PLACEHOLDER_SHAPE = re.compile(r"[A-Za-z0-9_*#<>\[\]-]{1,64}")
_KEY_NAME_SHAPE = re.compile(r"[A-Za-z0-9_.-]{1,64}")

_BEARER = re.compile(r"\b(?P<scheme>bearer)\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_URL_USERINFO = re.compile(r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)")
_KEY_VALUE = re.compile(
    r"(?<![A-Za-z0-9])(?P<key>password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|client[_-]?secret)"
    r"(?P<sep>\s*[:=]\s*)(?!bearer\b)[^\s,;&\"']+",
    re.IGNORECASE,
)
_API_KEYS = re.compile(
    r"\b(?:"
    r"(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|gh[oprsu]_[A-Za-z0-9]{36,}"
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"
    r"|[spr]k_(?:live|test)_[A-Za-z0-9]{16,}"
    r")\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (_BEARER, _URL_USERINFO, _KEY_VALUE, _API_KEYS, _EMAIL)


class LogRedactError(ValueError):
    """Raised when a record, line or configuration is malformed."""


def _normalize_key(key: str) -> str:
    """Compact a key name: lower-case, alphanumerics only (``API-Key`` -> ``apikey``)."""
    return "".join(ch for ch in key.lower() if ch.isascii() and ch.isalnum())


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings; validated on construction."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER_SHAPE.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be 1-64 characters from [A-Za-z0-9_*#<>[]-]")
        if any(pattern.search(self.placeholder) for pattern in _TEXT_PATTERNS):
            raise LogRedactError("placeholder must not itself look like a secret")
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        seen: set[str] = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME_SHAPE.fullmatch(key) or not _normalize_key(key):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
            normalized = _normalize_key(key)
            if normalized in seen:
                raise LogRedactError(f"duplicate sensitive key: {key!r}")
            seen.add(normalized)
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")

    @property
    def normalized_keys(self) -> frozenset[str]:
        return frozenset(_normalize_key(key) for key in self.sensitive_keys)


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record copy, the substitution count and the changed paths."""

    record: dict[str, Any]
    redaction_count: int
    redacted_paths: tuple[str, ...]


def _replacers(placeholder: str) -> tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], str]], ...]:
    return (
        (_BEARER, lambda m: f"{m['scheme']} {placeholder}"),
        (_URL_USERINFO, lambda m: placeholder),
        (_KEY_VALUE, lambda m: f"{m['key']}{m['sep']}{placeholder}"),
        (_API_KEYS, lambda m: placeholder),
        (_EMAIL, lambda m: placeholder),
    )


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> tuple[str, int]:
    """Return ``text`` with secrets replaced, and the number of replacements.

    Matches that already equal their replacement are left alone and not
    counted, so redacting twice changes nothing.
    """
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    RedactionConfig(placeholder=placeholder)
    return _redact_text(text, placeholder)


def _redact_text(text: str, placeholder: str) -> tuple[str, int]:
    count = 0
    for pattern, replace in _replacers(placeholder):

        def substitute(match: re.Match[str], replace: Callable[[re.Match[str]], str] = replace) -> str:
            nonlocal count
            replacement = replace(match)
            if replacement != match.group(0):
                count += 1
            return replacement

        text = pattern.sub(substitute, text)
    return text, count


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


class _Walker:
    def __init__(self, config: RedactionConfig) -> None:
        self.config = config
        self.sensitive = config.normalized_keys
        self.count = 0
        self.paths: list[str] = []

    def mark(self, path: str, count: int) -> None:
        self.count += count
        self.paths.append(path)

    def walk(self, value: Any, path: str, depth: int) -> Any:
        if depth > self.config.max_depth:
            raise LogRedactError(f"record nests deeper than max_depth={self.config.max_depth} at {path or '/'}")
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key in sorted(value, key=_checked_key):
                child_path = _pointer(path, key)
                child = value[key]
                if _normalize_key(key) in self.sensitive:
                    _check_json_value(child, child_path, depth + 1, self.config.max_depth)
                    if child != self.config.placeholder:
                        self.mark(child_path, 1)
                    result[key] = self.config.placeholder
                else:
                    result[key] = self.walk(child, child_path, depth + 1)
            return result
        if isinstance(value, list):
            return [self.walk(item, _pointer(path, index), depth + 1) for index, item in enumerate(value)]
        if isinstance(value, str):
            redacted, count = _redact_text(value, self.config.placeholder)
            if count:
                self.mark(path, count)
            return redacted
        _check_scalar(value, path)
        return value


def _checked_key(key: object) -> str:
    if not isinstance(key, str):
        raise LogRedactError(f"object keys must be strings, got {type(key).__name__}")
    return key


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")


def _check_json_value(value: Any, path: str, depth: int, max_depth: int) -> None:
    """Validate a subtree that is replaced wholesale, so bad input is never hidden."""
    if depth > max_depth:
        raise LogRedactError(f"record nests deeper than max_depth={max_depth} at {path}")
    if isinstance(value, dict):
        for key in sorted(value, key=_checked_key):
            _check_json_value(value[key], _pointer(path, key), depth + 1, max_depth)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, _pointer(path, index), depth + 1, max_depth)
    elif not isinstance(value, str):
        _check_scalar(value, path)


def redact_record(record: dict[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Redact a JSON-compatible log record (a ``dict`` with string keys).

    Values must be ``None``, ``bool``, ``int``, finite ``float``, ``str``,
    ``list`` or ``dict``; anything else raises ``LogRedactError``. The input
    is not modified.
    """
    if config is None:
        config = RedactionConfig()
    elif not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    if not isinstance(record, dict):
        raise LogRedactError(f"record must be a dict, got {type(record).__name__}")
    walker = _Walker(config)
    redacted = walker.walk(record, "", 0)
    return RedactionResult(record=redacted, redaction_count=walker.count, redacted_paths=tuple(walker.paths))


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
    """Redact one JSON log line holding an object; return canonical compact JSON.

    The line must be a single line (no ``\\n`` or ``\\r``, including a trailing
    one) holding exactly one JSON object without duplicate keys or
    ``NaN``/``Infinity`` constants.
    """
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("JSON nests too deeply") from exc
    if not isinstance(record, dict):
        raise LogRedactError("log line must hold a JSON object")
    result = redact_record(record, config)
    output = json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    try:
        output.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise LogRedactError("line contains an unpaired surrogate escape") from exc
    return output

"""Deterministic redaction of secrets from structured JSON log records (variant d30b-208).

``redact_record`` walks a JSON-compatible mapping and returns a
:class:`RedactionResult` holding a redacted deep copy, the number of
redactions made and the RFC 6901 JSON Pointers of every changed value.

Two mechanisms are applied:

* Values stored under a *sensitive key* (``password``, ``authorization``,
  ``api_key`` ...; matched case-insensitively with ``-`` treated as ``_``)
  are replaced wholesale by the placeholder, whatever their type.
* Every other string is scanned for bearer tokens, URL credentials,
  well-known API key formats, ``key=value`` credentials and email addresses,
  and each match is replaced by the placeholder.

``redact_json_line`` does the same for a single JSON object serialized on one
line and re-serializes it with sorted keys, so identical input always yields
byte-identical output.  Malformed input (non-object records, non-string keys,
duplicate keys, non-finite numbers, unsupported types, excessive nesting)
raises :class:`LogRedactError`.  Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "MAX_DEPTH_LIMIT",
    "LogRedactError",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 256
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

_KEY_RE = re.compile(r"[A-Za-z0-9_]+")
_PLACEHOLDER_RE = re.compile(r"[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?")

# Each pattern exposes the secret part as the group named ``secret``; the
# surrounding text (scheme, key name, ``Bearer`` keyword) is kept.  Order
# matters: URL credentials must be handled before the email pattern, which
# would otherwise claim ``password@host``.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bbearer\s+(?P<secret>[A-Za-z0-9\-._~+/]+=*)"),
    re.compile(r"(?i)\b[a-z][a-z0-9+.\-]*://(?P<secret>[^\s/:@]+:[^\s/@]+)@"),
    re.compile(r"\b(?P<secret>AKIA[0-9A-Z]{16})\b"),
    re.compile(r"\b(?P<secret>gh[pousr]_[A-Za-z0-9]{36,})\b"),
    re.compile(r"\b(?P<secret>sk-[A-Za-z0-9_\-]{16,})"),
    re.compile(r"\b(?P<secret>xox[abprs]-[A-Za-z0-9\-]{10,})"),
    re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|token|api[_\-]?key|access[_\-]?token)"
        r"\s*[=:]\s*(?P<secret>[^\s&,;\"']+)"
    ),
    re.compile(r"(?P<secret>[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})"),
)


class LogRedactError(ValueError):
    """Raised for invalid configuration or malformed log records."""


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings.

    ``sensitive_keys`` is normalized to a sorted, de-duplicated tuple of
    lower-case names; each must consist of letters, digits, ``_`` or ``-``.
    ``placeholder`` must be non-empty printable ASCII without surrounding
    whitespace.  ``max_depth`` bounds container nesting (1 to
    :data:`MAX_DEPTH_LIMIT`).
    """

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER_RE.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be non-empty printable ASCII without surrounding whitespace")
        if any(pattern.search(self.placeholder) for pattern in _PATTERNS):
            raise LogRedactError("placeholder must not itself look like a secret")
        if isinstance(self.sensitive_keys, (str, bytes)) or not isinstance(self.sensitive_keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        keys: set[str] = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str):
                raise LogRedactError(f"sensitive key must be a string, got {type(key).__name__}")
            normalized = _normalize_key(key)
            if not _KEY_RE.fullmatch(normalized):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
            keys.add(normalized)
        object.__setattr__(self, "sensitive_keys", tuple(sorted(keys)))
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")

    def is_sensitive(self, key: str) -> bool:
        """Return whether values under ``key`` are redacted wholesale."""
        return _normalize_key(key) in self.sensitive_keys


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of :func:`redact_record`.

    ``paths`` lists the JSON Pointer of every changed value in sorted order;
    ``count`` is the total number of replacements (a string may hold several).
    """

    record: dict[str, Any]
    count: int
    paths: tuple[str, ...]


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> tuple[str, int]:
    """Redact secret patterns in ``text``; return the new text and match count.

    Matches whose secret already equals ``placeholder`` are left alone and not
    counted, so redaction is idempotent.
    """
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    RedactionConfig(placeholder=placeholder)
    return _redact_text(text, placeholder)


def _redact_text(text: str, placeholder: str) -> tuple[str, int]:
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        if match.group("secret") == placeholder:
            return match.group(0)
        count += 1
        offset = match.start()
        start, end = match.span("secret")
        return match.group(0)[: start - offset] + placeholder + match.group(0)[end - offset :]

    for pattern in _PATTERNS:
        text = pattern.sub(replace, text)
    return text, count


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of the JSON-compatible ``record``.

    Keys of every output mapping are emitted in sorted order.  Raises
    :class:`LogRedactError` for non-mapping records, non-string keys,
    non-finite floats, unsupported value types or nesting beyond
    ``config.max_depth``.
    """
    config = config if config is not None else RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    paths: list[str] = []
    count = 0

    def walk(value: Any, path: str, depth: int) -> Any:
        nonlocal count
        if isinstance(value, Mapping):
            if depth >= config.max_depth:
                raise LogRedactError(f"nesting exceeds max_depth {config.max_depth} at {path or '/'}")
            for key in value:
                if not isinstance(key, str):
                    raise LogRedactError(f"keys must be strings, got {type(key).__name__} at {path or '/'}")
            out: dict[str, Any] = {}
            for key in sorted(value):
                child = _pointer(path, key)
                if config.is_sensitive(key):
                    _validate(value[key], child, depth + 1)
                    out[key] = config.placeholder
                    if value[key] != config.placeholder:
                        count += 1
                        paths.append(child)
                else:
                    out[key] = walk(value[key], child, depth + 1)
            return out
        if isinstance(value, list):
            if depth >= config.max_depth:
                raise LogRedactError(f"nesting exceeds max_depth {config.max_depth} at {path or '/'}")
            return [walk(item, _pointer(path, index), depth + 1) for index, item in enumerate(value)]
        if isinstance(value, str):
            redacted, found = _redact_text(value, config.placeholder)
            if found:
                count += found
                paths.append(path)
            return redacted
        _validate(value, path, depth)
        return value

    def _validate(value: Any, path: str, depth: int) -> None:
        if value is None or isinstance(value, (bool, int, str)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite number at {path}")
            return
        if isinstance(value, Mapping):
            if depth >= config.max_depth:
                raise LogRedactError(f"nesting exceeds max_depth {config.max_depth} at {path}")
            for key, item in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"keys must be strings, got {type(key).__name__} at {path}")
                _validate(item, _pointer(path, key), depth + 1)
            return
        if isinstance(value, list):
            if depth >= config.max_depth:
                raise LogRedactError(f"nesting exceeds max_depth {config.max_depth} at {path}")
            for index, item in enumerate(value):
                _validate(item, _pointer(path, index), depth + 1)
            return
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")

    redacted = walk(record, "", 0)
    return RedactionResult(record=redacted, count=count, paths=tuple(sorted(paths)))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key: {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number: {name}")


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON object log line and return it re-serialized.

    The output uses sorted keys and compact separators.  The line must be a
    single JSON object with no line breaks (a trailing newline is rejected).
    """
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("JSON nesting too deep") from exc
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

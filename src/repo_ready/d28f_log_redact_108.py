"""Redact secrets from structured JSON log records (variant d28f-108).

A log record is a JSON object: a ``dict`` with ``str`` keys whose values are
``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list`` or ``dict``.
Redaction never mutates its input and returns a new record whose objects have
their keys sorted, so equal inputs always produce identical output.

Two rules are applied while walking a record depth-first:

* A value stored under a *sensitive key* (``password``, ``authorization``,
  ``api_key`` and friends; compared case-insensitively with ``-`` treated as
  ``_``) is replaced wholesale by the placeholder, whatever its type.
* Every other string value is scanned for secret patterns, applied in this
  fixed order: credentials embedded in URLs (``scheme://user:pass@host``),
  ``key=value`` / ``key: value`` credential assignments, ``Bearer`` tokens,
  well-known API key formats (AWS access key IDs, ``sk_live_``-style keys,
  GitHub tokens) and e-mail addresses.

Object keys themselves are never rewritten.  Each redaction is reported as an
RFC 6901 JSON pointer to the affected value, in traversal order.

Only the Python standard library is used.
"""

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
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

_URL_CREDENTIALS = re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)")
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)(\s*[=:]\s*)[^\s,;&]+"
)
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]+=*")
_API_KEYS = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b"
    r"|\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{36,}\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


class LogRedactError(ValueError):
    """Raised when a record, JSON line or configuration is invalid."""


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionConfig:
    """Options controlling redaction.

    ``placeholder`` is a non-empty single-line string substituted for secrets.
    ``sensitive_keys`` names keys whose values are always redacted.
    ``max_depth`` bounds container nesting; the record itself has depth 1.
    """

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-empty string")
        if "\n" in self.placeholder or "\r" in self.placeholder:
            raise LogRedactError("placeholder must be a single line")
        if not isinstance(self.sensitive_keys, frozenset):
            raise LogRedactError("sensitive_keys must be a frozenset of strings")
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not key.strip():
                raise LogRedactError("sensitive_keys must contain non-empty strings")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if self.max_depth < 1:
            raise LogRedactError("max_depth must be at least 1")
        normalized = frozenset(_normalize_key(key) for key in self.sensitive_keys)
        object.__setattr__(self, "sensitive_keys", normalized)

    def is_sensitive(self, key: str) -> bool:
        """Return whether values under ``key`` are always redacted."""
        return _normalize_key(key) in self.sensitive_keys


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus JSON pointers to every value that changed."""

    record: dict[str, Any]
    redacted_paths: tuple[str, ...] = field(default=())

    @property
    def count(self) -> int:
        return len(self.redacted_paths)

    def to_json(self) -> str:
        """Serialize the record compactly with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> str:
    """Return ``text`` with every recognised secret pattern replaced."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, not {type(text).__name__}")
    if not isinstance(placeholder, str) or not placeholder.strip():
        raise LogRedactError("placeholder must be a non-empty string")
    text = _URL_CREDENTIALS.sub(lambda m: placeholder, text)
    text = _CREDENTIAL_ASSIGNMENT.sub(lambda m: m.group(1) + m.group(2) + placeholder, text)
    text = _BEARER.sub(lambda m: m.group(1) + " " + placeholder, text)
    text = _API_KEYS.sub(lambda m: placeholder, text)
    return _EMAIL.sub(lambda m: placeholder, text)


def _pointer(parent: str, token: str | int) -> str:
    return parent + "/" + str(token).replace("~", "~0").replace("/", "~1")


class _Redactor:
    def __init__(self, config: RedactionConfig) -> None:
        self.config = config
        self.paths: list[str] = []

    def object(self, value: dict[Any, Any], path: str, depth: int) -> dict[str, Any]:
        self._check_depth(path, depth)
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"{path or '/'}: object keys must be strings, got {type(key).__name__}")
        result: dict[str, Any] = {}
        for key in sorted(value):
            child_path = _pointer(path, key)
            if self.config.is_sensitive(key):
                self._validate(value[key], child_path, depth + 1)
                result[key] = self.config.placeholder
                self.paths.append(child_path)
            else:
                result[key] = self.value(value[key], child_path, depth + 1)
        return result

    def value(self, value: Any, path: str, depth: int) -> Any:
        if isinstance(value, str):
            redacted = redact_text(value, self.config.placeholder)
            if redacted != value:
                self.paths.append(path)
            return redacted
        if isinstance(value, dict):
            return self.object(value, path, depth)
        if isinstance(value, list):
            self._check_depth(path, depth)
            return [self.value(item, _pointer(path, index), depth + 1) for index, item in enumerate(value)]
        self._check_scalar(value, path)
        return value

    def _validate(self, value: Any, path: str, depth: int) -> None:
        """Check a value that will be discarded is still well-formed JSON."""
        if isinstance(value, dict):
            self._check_depth(path, depth)
            for key, item in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"{path}: object keys must be strings, got {type(key).__name__}")
                self._validate(item, _pointer(path, key), depth + 1)
        elif isinstance(value, list):
            self._check_depth(path, depth)
            for index, item in enumerate(value):
                self._validate(item, _pointer(path, index), depth + 1)
        elif not isinstance(value, str):
            self._check_scalar(value, path)

    def _check_depth(self, path: str, depth: int) -> None:
        if depth > self.config.max_depth:
            raise LogRedactError(f"{path}: nesting exceeds max_depth {self.config.max_depth}")

    @staticmethod
    def _check_scalar(value: Any, path: str) -> None:
        if value is None or isinstance(value, (bool, int)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"{path}: non-finite number {value!r} is not valid JSON")
            return
        raise LogRedactError(f"{path}: unsupported value type {type(value).__name__}")


def redact_record(record: dict[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Redact one log record; the input is left untouched."""
    if config is None:
        config = RedactionConfig()
    elif not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    if not isinstance(record, dict):
        raise LogRedactError(f"record must be a JSON object, not {type(record).__name__}")
    redactor = _Redactor(config)
    redacted = redactor.object(record, "", 1)
    return RedactionResult(record=redacted, redacted_paths=tuple(redactor.paths))


def redact_records(
    records: Iterable[dict[str, Any]], config: RedactionConfig | None = None
) -> tuple[RedactionResult, ...]:
    """Redact records in order; an error names the index of the bad record."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise LogRedactError("records must be an iterable of JSON objects")
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, config))
        except LogRedactError as exc:
            raise LogRedactError(f"record {index}: {exc}") from exc
    return tuple(results)


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-standard JSON constant {name}")


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Parse one JSON-lines record, redact it and return compact sorted JSON."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, not {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg} at column {exc.colno}") from exc
    except RecursionError as exc:
        raise LogRedactError("malformed JSON: nesting too deep") from exc
    return redact_record(record, config).to_json()

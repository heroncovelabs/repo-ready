"""Redact secrets from structured JSON log records (variant d28f-038).

``redact_record(record)`` returns a redacted deep copy of a JSON-compatible log
record, the paths of every value that changed, and per-rule match counts:

- values under secret-named keys (``password``, ``api_key``, ``Authorization``,
  ``session_token``, ...) are replaced wholesale, whatever their type, except
  ``null`` which carries nothing to hide;
- every other string is scanned, in this order, for credentials embedded in
  URLs, bearer tokens, well-known API key shapes (AWS, GitHub, Slack, ``sk-``
  keys), ``key=value`` credential assignments, and email addresses.

``redact_json_line`` applies the same to one JSON-encoded log line and
re-serialises it compactly with sorted keys. Output is deterministic: mapping
keys are emitted in sorted order, paths follow that traversal order, and
redacting an already redacted record changes nothing. Error messages name the
offending path but never echo input values. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)
_SENSITIVE_KEY_RULE = "sensitive-key"

# (rule, pattern) applied in order to free-text strings. Each pattern captures the
# text to keep as ``keep`` and the text to replace as ``secret``.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "url-credential",
        re.compile(r"(?P<keep>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<secret>[^\s/@]+)(?=@)", re.IGNORECASE),
    ),
    ("bearer", re.compile(r"(?P<keep>\bBearer\s+)(?P<secret>[A-Za-z0-9._~+/-]+=*)", re.IGNORECASE)),
    (
        "api-key",
        re.compile(
            r"(?P<keep>)(?P<secret>\b(?:"
            r"(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|gh[oprsu]_[A-Za-z0-9]{36,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r")\b)"
        ),
    ),
    (
        "credential",
        re.compile(
            r"(?P<keep>(?<![\w.-])[\w.-]*?(?:api[_-]?key|access[_-]?key|passw(?:or)?d|secret|token)[\w.-]*"
            r"[\"']?\s*[:=]\s*[\"']?)(?P<secret>[^\s\"',;&]+)",
            re.IGNORECASE,
        ),
    ),
    (
        "email",
        re.compile(r"(?P<keep>)(?P<secret>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)"),
    ),
)


class LogRedactError(ValueError):
    """Raised for invalid configuration or malformed log records."""


def _compact(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings.

    ``extra_sensitive_keys`` adds key-name fragments, matched like the built-in
    ones after lower-casing and dropping non-alphanumerics. ``max_depth`` bounds
    container nesting; the record itself is depth 1.
    """

    placeholder: str = REDACTED
    extra_sensitive_keys: tuple[str, ...] = ()
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-empty string")
        if not isinstance(self.extra_sensitive_keys, tuple):
            raise LogRedactError("extra_sensitive_keys must be a tuple of strings")
        for key in self.extra_sensitive_keys:
            if not isinstance(key, str) or not _compact(key):
                raise LogRedactError("extra_sensitive_keys entries must contain letters or digits")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")

    @property
    def key_fragments(self) -> tuple[str, ...]:
        extra = (_compact(key) for key in self.extra_sensitive_keys)
        return tuple(sorted(set(_SECRET_KEY_FRAGMENTS).union(extra)))


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record, the changed paths in traversal order, and sorted (rule, count) pairs."""

    record: dict[str, object]
    paths: tuple[str, ...]
    counts: tuple[tuple[str, int], ...]

    @property
    def redacted(self) -> bool:
        return bool(self.paths)


def _child_path(path: str, key: str) -> str:
    return f"{path}.{key}" if key.isidentifier() else f"{path}[{json.dumps(key)}]"


class _Redactor:
    def __init__(self, config: RedactionConfig) -> None:
        self.config = config
        self.fragments = config.key_fragments
        self.paths: list[str] = []
        self.counts: dict[str, int] = {}

    def record(self, record: object) -> dict[str, object]:
        if not isinstance(record, Mapping):
            raise LogRedactError("record must be a JSON object")
        return self.mapping(record, "$", 1)

    def mapping(self, value: Mapping[object, object], path: str, depth: int) -> dict[str, object]:
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"{path} has a non-string key")
        result: dict[str, object] = {}
        for key in sorted(value):  # type: ignore[type-var]
            child = _child_path(path, key)
            item = value[key]
            if any(fragment in _compact(key) for fragment in self.fragments):
                self.validate(item, child, depth + 1)
                result[key] = self.mask(item, child)
            else:
                result[key] = self.value(item, child, depth + 1)
        return result

    def value(self, value: object, path: str, depth: int) -> object:
        if isinstance(value, str):
            return self.text(value, path)
        if isinstance(value, Mapping):
            self.check_depth(path, depth)
            return self.mapping(value, path, depth)
        if isinstance(value, (list, tuple)):
            self.check_depth(path, depth)
            return [self.value(item, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        self.validate_scalar(value, path)
        return value

    def validate(self, value: object, path: str, depth: int) -> None:
        if isinstance(value, Mapping):
            self.check_depth(path, depth)
            for key, item in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"{path} has a non-string key")
                self.validate(item, _child_path(path, key), depth + 1)
        elif isinstance(value, (list, tuple)):
            self.check_depth(path, depth)
            for index, item in enumerate(value):
                self.validate(item, f"{path}[{index}]", depth + 1)
        elif not isinstance(value, str):
            self.validate_scalar(value, path)

    def validate_scalar(self, value: object, path: str) -> None:
        if value is None or isinstance(value, (bool, int)):
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"{path} is not a finite number")
            return
        raise LogRedactError(f"{path} has unsupported type {type(value).__name__}")

    def check_depth(self, path: str, depth: int) -> None:
        if depth > self.config.max_depth:
            raise LogRedactError(f"{path} exceeds max_depth {self.config.max_depth}")

    def mask(self, value: object, path: str) -> object:
        if value is None or value == self.config.placeholder:
            return value
        self.paths.append(path)
        self.counts[_SENSITIVE_KEY_RULE] = self.counts.get(_SENSITIVE_KEY_RULE, 0) + 1
        return self.config.placeholder

    def text(self, value: str, path: str) -> str:
        placeholder = self.config.placeholder
        changed = False
        for rule, pattern in _TEXT_RULES:
            hits = 0

            def replace(match: re.Match[str]) -> str:
                nonlocal hits
                if match.group("secret") == placeholder:
                    return match.group(0)
                hits += 1
                return match.group("keep") + placeholder

            value = pattern.sub(replace, value)
            if hits:
                changed = True
                self.counts[rule] = self.counts.get(rule, 0) + hits
        if changed:
            self.paths.append(path)
        return value


def redact_record(record: Mapping[str, object], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record``, which must be JSON-compatible."""
    redactor = _Redactor(config if config is not None else RedactionConfig())
    redacted = redactor.record(record)
    return RedactionResult(redacted, tuple(redactor.paths), tuple(sorted(redactor.counts.items())))


def redact_records(
    records: Iterable[Mapping[str, object]], config: RedactionConfig | None = None
) -> tuple[RedactionResult, ...]:
    """Redact each record in order; errors are prefixed with the record index."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise LogRedactError("records must be an iterable of JSON objects")
    config = config if config is not None else RedactionConfig()
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, config))
        except LogRedactError as exc:
            raise LogRedactError(f"records[{index}]: {exc}") from None
    return tuple(results)


def _reject_constant(name: str) -> object:
    raise LogRedactError("line contains a non-finite number")


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and re-serialise it compactly with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        raise LogRedactError("line is not valid JSON") from None
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

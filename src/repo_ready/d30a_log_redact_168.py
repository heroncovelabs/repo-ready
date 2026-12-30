"""Redact credentials and personal data from structured JSON log records.

Records are JSON objects (``dict`` with string keys).  Two mechanisms apply:

* values stored under a sensitive key (``password``, ``authorization`` ...)
  are replaced wholesale, whatever their type;
* every other string value is scanned for bearer tokens, API keys, ``key=value``
  credentials, URL credentials and email addresses, and only the secret part
  is replaced.

Output is deterministic: object keys are emitted in sorted order and the
redaction report follows that same traversal order.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 64
# Kept well below Python's default recursion limit, as traversal is recursive.
MAX_DEPTH_LIMIT = 256
SENSITIVE_KEY_RULE = "sensitive_key"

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

# Each pattern marks the part to replace with a ``(?P<secret>...)`` group;
# anything outside that group (prefixes such as ``Bearer``) is kept.
_TEXT_RULES: tuple[tuple[str, str], ...] = (
    ("url_credentials", r"://(?P<secret>[^\s/:@]+:[^\s/@]+)@"),
    ("bearer_token", r"(?i:\b(?:bearer|basic))[ \t]+(?P<secret>[A-Za-z0-9\-._~+/]+=*)"),
    (
        "key_value_credential",
        r"(?i:\b(?:[a-z0-9]+[_-])*(?:password|passwd|pwd|secret|token|api[_-]?key))"
        r"[ \t]*[=:][ \t]*(?:(?i:bearer|basic)[ \t]+)?(?P<secret>[^\s&,;\"']+)",
    ),
    ("aws_access_key", r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16})\b"),
    ("github_token", r"\b(?P<secret>gh[pousr]_[A-Za-z0-9]{36,255})\b"),
    ("stripe_key", r"\b(?P<secret>[rs]k_(?:live|test)_[A-Za-z0-9]{16,})\b"),
    ("jwt", r"\b(?P<secret>eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"),
    (
        "email",
        r"(?P<secret>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)",
    ),
)

TEXT_RULE_NAMES: tuple[str, ...] = tuple(name for name, _ in _TEXT_RULES)

# One alternation scanned left to right, so a replaced span is never re-scanned.
_COMBINED = re.compile(
    "|".join(
        f"(?P<r{index}>{pattern.replace('(?P<secret>', f'(?P<s{index}>')})"
        for index, (_, pattern) in enumerate(_TEXT_RULES)
    )
)

_SENSITIVE_KEY_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")

PathPart = str | int


class LogRedactError(ValueError):
    """Raised when a record, line or configuration value is invalid."""


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionConfig:
    """Validated redaction settings."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if (
            not isinstance(self.placeholder, str)
            or not 1 <= len(self.placeholder) <= 64
            or not self.placeholder.isprintable()
        ):
            raise LogRedactError("placeholder must be 1-64 printable characters")
        if isinstance(self.sensitive_keys, (str, bytes)) or not isinstance(self.sensitive_keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        keys = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str):
                raise LogRedactError(f"sensitive key must be a string, got {type(key).__name__}")
            normalized = _normalize_key(key)
            if not _SENSITIVE_KEY_RE.fullmatch(normalized):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
            keys.add(normalized)
        object.__setattr__(self, "sensitive_keys", frozenset(keys))
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """One rule that fired at one location of a record."""

    path: tuple[PathPart, ...]
    rule: str
    count: int = 1


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus a report of what was replaced."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def _resolve(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    return config


def _redact_string(text: str, placeholder: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}

    def replace(match: re.Match[str]) -> str:
        index = int(match.lastgroup[1:])
        name = TEXT_RULE_NAMES[index]
        counts[name] = counts.get(name, 0) + 1
        start, end = match.span(f"s{index}")
        offset = match.start()
        whole = match.group()
        return whole[: start - offset] + placeholder + whole[end - offset :]

    return _COMBINED.sub(replace, text), counts


def redact_text(text: str, config: RedactionConfig | None = None) -> str:
    """Return ``text`` with every recognised secret replaced."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    return _redact_string(text, _resolve(config).placeholder)[0]


def _redact_value(
    value: Any,
    path: tuple[PathPart, ...],
    depth: int,
    config: RedactionConfig,
    report: list[Redaction],
) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_format_path(path)}")
        return value
    if isinstance(value, str):
        redacted, counts = _redact_string(value, config.placeholder)
        report.extend(Redaction(path, rule, counts[rule]) for rule in sorted(counts))
        return redacted
    if isinstance(value, (list, Mapping)) and depth > config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth={config.max_depth} at {_format_path(path)}")
    if isinstance(value, list):
        return [_redact_value(item, (*path, index), depth + 1, config, report) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        return _redact_object(value, path, depth, config, report)
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {_format_path(path)}")


def _redact_object(
    record: Mapping[Any, Any],
    path: tuple[PathPart, ...],
    depth: int,
    config: RedactionConfig,
    report: list[Redaction],
) -> dict[str, Any]:
    for key in record:
        if not isinstance(key, str):
            raise LogRedactError(f"object keys must be strings, got {type(key).__name__} at {_format_path(path)}")
    result: dict[str, Any] = {}
    for key in sorted(record):
        child = (*path, key)
        if _normalize_key(key) in config.sensitive_keys:
            # Still validate the hidden value so malformed records are refused.
            _redact_value(record[key], child, depth + 1, config, [])
            result[key] = config.placeholder
            report.append(Redaction(child, SENSITIVE_KEY_RULE))
        else:
            result[key] = _redact_value(record[key], child, depth + 1, config, report)
    return result


def _format_path(path: tuple[PathPart, ...]) -> str:
    parts = ["$"]
    for part in path:
        parts.append(f"[{part}]" if isinstance(part, int) else f".{part}")
    return "".join(parts)


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Redact a JSON-compatible log record without mutating it."""
    config = _resolve(config)
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    report: list[Redaction] = []
    redacted = _redact_object(record, (), 1, config, report)
    return RedactionResult(redacted, tuple(report))


def _reject_constant(token: str) -> Any:
    raise LogRedactError(f"non-finite number {token} is not valid JSON")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and return it as canonical compact JSON."""
    config = _resolve(config)
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg}") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_json_lines(lines: Iterable[str], config: RedactionConfig | None = None) -> list[str]:
    """Redact JSON log lines in order; errors name the 1-based line number."""
    config = _resolve(config)
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise LogRedactError("lines must be an iterable of strings")
    output: list[str] = []
    for number, line in enumerate(lines, start=1):
        try:
            output.append(redact_json_line(line, config))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return output

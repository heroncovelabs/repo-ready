"""Deterministic redaction of secrets in structured JSON log records (variant d30a-048).

Values stored under sensitive keys (``password``, ``authorization``, ...) are
replaced wholesale. Every other string value is scanned for bearer tokens,
API keys, credential assignments, URL credentials, and email addresses.
Records are traversed in sorted key order and serialised with sorted keys, so
identical input always produces identical output and redaction reports.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 64

DEFAULT_SENSITIVE_KEYS: frozenset[str] = frozenset(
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

_KEY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
MAX_PLACEHOLDER_LENGTH = 64


def _is_valid_placeholder(placeholder: object) -> bool:
    """1-64 printable characters with no leading or trailing whitespace."""
    return (
        isinstance(placeholder, str)
        and 1 <= len(placeholder) <= MAX_PLACEHOLDER_LENGTH
        and placeholder.isprintable()
        and placeholder == placeholder.strip()
    )


class LogRedactError(ValueError):
    """Raised when a record, line, or configuration is malformed."""


@dataclass(frozen=True)
class RedactionRule:
    """A named pattern whose ``secret`` group is replaced by the placeholder."""

    name: str
    pattern: re.Pattern[str]


# Applied in this order; URL credentials go first so ``user:pw@host`` is not
# half-consumed by the email rule.
RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        "url_credentials",
        re.compile(r"(?i)\b[a-z][a-z0-9+.\-]*://(?P<secret>[^/\s:@]+:[^/\s@]+)@"),
    ),
    RedactionRule(
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+(?P<secret>[A-Za-z0-9\-._~+/]+=*)"),
    ),
    RedactionRule(
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|token)"
            r"\s*[=:]\s*(?P<secret>[^\s&;,\"']+)"
        ),
    ),
    RedactionRule(
        "aws_access_key",
        re.compile(r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16})\b"),
    ),
    RedactionRule(
        "provider_api_key",
        re.compile(
            r"\b(?P<secret>(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{36})\b"
        ),
    ),
    RedactionRule(
        "email",
        re.compile(r"\b(?P<secret>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b"),
    ),
)


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionConfig:
    """Validated redaction settings."""

    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = DEFAULT_PLACEHOLDER
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        keys = self.sensitive_keys
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        normalized: set[str] = set()
        for key in keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
            normalized.add(_normalize_key(key))
        object.__setattr__(self, "sensitive_keys", frozenset(normalized))

        if not _is_valid_placeholder(self.placeholder):
            raise LogRedactError("placeholder must be 1-64 printable characters without surrounding spaces")
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer in 1..{MAX_DEPTH_LIMIT}")


@dataclass(frozen=True, order=True)
class Redaction:
    """One redacted location: a JSON Pointer path, the rule, and match count."""

    path: str
    rule: str
    count: int = 1


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus a sorted report of what changed."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return sum(item.count for item in self.redactions)


def _pointer(parent: str, token: str | int) -> str:
    text = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{text}"


def redact_text(text: str, placeholder: str = DEFAULT_PLACEHOLDER) -> tuple[str, dict[str, int]]:
    """Apply every rule to ``text``; return the new text and per-rule counts."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    if not _is_valid_placeholder(placeholder):
        raise LogRedactError("placeholder must be 1-64 printable characters without surrounding spaces")
    counts: dict[str, int] = {}
    for rule in RULES:
        hits = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal hits
            if match.group("secret") == placeholder:
                return match.group(0)
            hits += 1
            start, end = match.span("secret")
            offset = match.start()
            whole = match.group(0)
            return whole[: start - offset] + placeholder + whole[end - offset :]

        text = rule.pattern.sub(replace, text)
        if hits:
            counts[rule.name] = hits
    return text, counts


def _redact_value(
    value: Any, path: str, depth: int, config: RedactionConfig, found: list[Redaction]
) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return value
    if isinstance(value, str):
        redacted, counts = redact_text(value, config.placeholder)
        found.extend(Redaction(path, name, count) for name, count in counts.items())
        return redacted
    if depth >= config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth={config.max_depth} at {path or '/'}")
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, config, found)
    if isinstance(value, list):
        return [
            _redact_value(item, _pointer(path, index), depth + 1, config, found)
            for index, item in enumerate(value)
        ]
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")


def _redact_mapping(
    record: Mapping[Any, Any], path: str, depth: int, config: RedactionConfig, found: list[Redaction]
) -> dict[str, Any]:
    for key in record:
        if not isinstance(key, str):
            raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
    result: dict[str, Any] = {}
    for key in sorted(record):
        child = _pointer(path, key)
        if _normalize_key(key) in config.sensitive_keys:
            result[key] = config.placeholder
            if record[key] != config.placeholder:
                found.append(Redaction(child, "sensitive_key"))
        else:
            result[key] = _redact_value(record[key], child, depth, config, found)
    return result


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record``; the input is not modified."""
    config = config or RedactionConfig()
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    found: list[Redaction] = []
    redacted = _redact_mapping(record, "", 1, config, found)
    return RedactionResult(redacted, tuple(sorted(found)))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def parse_record(line: str) -> dict[str, Any]:
    """Parse one JSON log line strictly into an object."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("record nesting is too deep") from exc
    if not isinstance(record, dict):
        raise LogRedactError("log line must contain a JSON object")
    return record


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and return canonical JSON (sorted keys, compact)."""
    result = redact_record(parse_record(line), config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def redact_json_lines(lines: Sequence[str], config: RedactionConfig | None = None) -> list[str]:
    """Redact each line in order; errors name the zero-based offending line."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise LogRedactError("lines must be a sequence of strings")
    output: list[str] = []
    for index, line in enumerate(lines):
        try:
            output.append(redact_json_line(line, config))
        except LogRedactError as exc:
            raise LogRedactError(f"line {index}: {exc}") from exc
    return output

"""Redact secrets from structured JSON log records (variant d30a-208).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted deep copy plus one ``Redaction`` per
replaced secret. Two kinds of redaction are applied:

- values stored under a sensitive key (``password``, ``apiKey``,
  ``Authorization``, ``session_id``, ...) are replaced whole, whatever their
  type; ``None`` is kept because it leaks nothing;
- inside every other string, bearer tokens, well-known API key shapes,
  credentials embedded in URLs, inline ``password=...`` style assignments and
  email addresses are replaced in place.

``redact_json_line(line)`` does the same for a single serialized JSON object
and returns canonical JSON (sorted keys, compact separators).

Input is validated strictly: only dicts with string keys, lists, strings,
finite numbers, booleans and ``None`` are accepted, nesting is bounded, and a
JSON line must be one non-empty object with no duplicate keys, ``NaN`` or line
breaks. Dict keys are visited in sorted order, so output and the redaction
list are fully deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
_MAX_DEPTH_LIMIT = 256

# Fragments of a compacted (lower-cased, alphanumeric-only) key that mark it as sensitive.
_SENSITIVE_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "sessionid",
    "token",
)

_PLACEHOLDER = re.compile(r"[^\s\x00-\x1f\x7f]+(?: [^\s\x00-\x1f\x7f]+)*")
_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]+")

# Tokens shorter than 16 characters are left alone so prose such as "bearer of news" survives.
_BEARER = re.compile(r"\b(?P<scheme>Bearer)\s+(?P<value>[A-Za-z0-9\-._~+/]{16,}=*)", re.IGNORECASE)
_API_KEYS = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"),  # GitHub token
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),  # Slack token
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),  # sk- prefixed secret keys
)
_URL_CREDENTIAL = re.compile(r"\b(?P<prefix>[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"\b(?P<prefix>(?:password|passwd|pwd|secret|token|api[_-]?key)\s*[:=]\s*)(?P<value>[^\s,;&\"']+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

Path = tuple[str | int, ...]


class LogRedactError(ValueError):
    """Raised when a record, JSON line or configuration is malformed."""


@dataclass(frozen=True)
class RedactionConfig:
    """Options for redaction.

    ``placeholder`` replaces each secret, ``extra_sensitive_keys`` adds key
    names whose values are always replaced (matched like the built-in ones,
    ignoring case and punctuation) and ``max_depth`` bounds record nesting.
    """

    placeholder: str = REDACTED
    extra_sensitive_keys: tuple[str, ...] = ()
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be a non-empty single-line string without edge whitespace")
        if not isinstance(self.extra_sensitive_keys, tuple):
            raise LogRedactError("extra_sensitive_keys must be a tuple of strings")
        for key in self.extra_sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key) or not _compact(key):
                raise LogRedactError(f"invalid sensitive key name: {key!r}")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= _MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {_MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """One replaced secret: where it was found and which rule matched."""

    path: Path
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied, in visit order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default=())

    @property
    def rule_counts(self) -> dict[str, int]:
        """Number of redactions per rule, keyed in sorted rule order."""
        counts: dict[str, int] = {}
        for redaction in self.redactions:
            counts[redaction.rule] = counts.get(redaction.rule, 0) + 1
        return dict(sorted(counts.items()))


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record`` and the redactions applied."""
    config = _check_config(config)
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    sensitive = _SENSITIVE_KEY_FRAGMENTS + tuple(_compact(key) for key in config.extra_sensitive_keys)
    redactions: list[Redaction] = []
    redacted = _redact_value(record, (), 1, config, sensitive, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one serialized JSON object and return it as canonical JSON."""
    config = _check_config(config)
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth}") from exc
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    return config


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isascii() and ch.isalnum())


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key: {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number not allowed: {name}")


def _redact_value(
    value: Any,
    path: Path,
    depth: int,
    config: RedactionConfig,
    sensitive: tuple[str, ...],
    redactions: list[Redaction],
) -> Any:
    if isinstance(value, Mapping):
        if depth > config.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth}")
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"keys must be strings, got {key!r} at {_format_path(path)}")
        result: dict[str, Any] = {}
        for key in sorted(value):
            child = value[key]
            child_path = path + (key,)
            compact = _compact(key)
            if child is not None and compact and any(fragment in compact for fragment in sensitive):
                _validate(child, child_path, depth + 1, config.max_depth)
                result[key] = config.placeholder
                redactions.append(Redaction(child_path, "sensitive-key"))
            else:
                result[key] = _redact_value(child, child_path, depth + 1, config, sensitive, redactions)
        return result
    if isinstance(value, list):
        if depth > config.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth}")
        return [
            _redact_value(item, path + (index,), depth + 1, config, sensitive, redactions)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        return _redact_string(value, path, config.placeholder, redactions)
    _validate(value, path, depth, config.max_depth)
    return value


def _validate(value: Any, path: Path, depth: int, max_depth: int) -> None:
    """Check that ``value`` is JSON-compatible without redacting it."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_format_path(path)}")
        return
    if isinstance(value, (Mapping, list)):
        if depth > max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {max_depth}")
        if isinstance(value, Mapping):
            items = []
            for key, child in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"keys must be strings, got {key!r} at {_format_path(path)}")
                items.append((key, child))
        else:
            items = list(enumerate(value))
        for key, child in items:
            _validate(child, path + (key,), depth + 1, max_depth)
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {_format_path(path)}")


def _redact_string(text: str, path: Path, placeholder: str, redactions: list[Redaction]) -> str:
    def substitute(pattern: re.Pattern[str], rule: str, keep_prefix: Callable[[re.Match[str]], str]) -> None:
        nonlocal text

        def replace(match: re.Match[str]) -> str:
            if "value" in pattern.groupindex and match.group("value") == placeholder:
                return match.group(0)
            redactions.append(Redaction(path, rule))
            return keep_prefix(match) + placeholder

        text = pattern.sub(replace, text)

    # URL credentials go first so ``user:pass@host.com`` is not mistaken for an email.
    substitute(_URL_CREDENTIAL, "url-credential", lambda m: m.group("prefix"))
    substitute(_BEARER, "bearer-token", lambda m: m.group("scheme") + " ")
    for pattern in _API_KEYS:
        substitute(pattern, "api-key", lambda m: "")
    substitute(_ASSIGNMENT, "credential-assignment", lambda m: m.group("prefix"))
    substitute(_EMAIL, "email", lambda m: "")
    return text


def _format_path(path: Path) -> str:
    rendered = "$"
    for part in path:
        rendered += f"[{part}]" if isinstance(part, int) else f"[{part!r}]"
    return rendered

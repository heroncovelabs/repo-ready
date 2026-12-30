"""Redact secrets from structured JSON log records (variant d30a-138).

``redact_record(record)`` walks a JSON-compatible mapping and returns a
redacted deep copy plus a sorted list of what was redacted:

- the whole value of any key whose compacted name (lower-cased,
  alphanumeric-only) contains a sensitive fragment such as ``token``,
  ``password`` or ``apikey``;
- inside every other string value: credentials embedded in URLs, bearer
  tokens, JSON web tokens, AWS access key ids, GitHub tokens, ``key=value``
  credential assignments and email addresses.

``redact_json_line(line)`` does the same for one JSON-lines record and returns
canonical JSON (sorted keys, compact separators). Keys themselves are never
rewritten. Malformed input raises ``LogRedactError`` with a message that names
the offending location but never echoes the value. Only the Python standard
library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "accesskey",
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)
SENSITIVE_KEY_RULE = "sensitive-key"
MAX_DEPTH_LIMIT = 1000

_FRAGMENT = re.compile(r"[a-z0-9]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")

# (rule, pattern) applied in order to string values; the ``secret`` group is the span replaced.
_STRING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<secret>[^\s/@]+)@", re.IGNORECASE)),
    ("bearer-token", re.compile(r"\bbearer\s+(?P<secret>[A-Za-z0-9._~+/-]{8,}=*)", re.IGNORECASE)),
    ("jwt", re.compile(r"(?P<secret>\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)")),
    ("aws-access-key", re.compile(r"(?P<secret>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)")),
    ("github-token", re.compile(r"(?P<secret>\bgh[oprsu]_[A-Za-z0-9]{36,}\b)")),
    (
        "credential-assignment",
        re.compile(
            r"[A-Za-z0-9_.-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key)[A-Za-z0-9_.-]*"
            r"\s*[=:]\s*(?P<quote>[\"']?)(?P<secret>[^\s\"',;&]+)(?P=quote)",
            re.IGNORECASE,
        ),
    ),
    (
        "email",
        re.compile(r"(?<![A-Za-z0-9._%+-])(?P<secret>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b"),
    ),
)


class LogRedactError(ValueError):
    """Raised for invalid configuration or malformed log records."""


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings.

    ``sensitive_keys`` are lower-case alphanumeric fragments matched as
    substrings of compacted key names; an empty tuple disables key-based
    redaction. ``max_depth`` bounds container nesting, the record itself
    counting as depth 1.
    """

    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        for fragment in self.sensitive_keys:
            if not isinstance(fragment, str) or _FRAGMENT.fullmatch(fragment) is None:
                raise LogRedactError("sensitive_keys entries must be non-empty lower-case alphanumeric strings")
        if len(set(self.sensitive_keys)) != len(self.sensitive_keys):
            raise LogRedactError("sensitive_keys must not contain duplicates")
        if not isinstance(self.placeholder, str) or not self.placeholder or not self.placeholder.isprintable():
            raise LogRedactError("placeholder must be a non-empty printable string")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True, order=True)
class Redaction:
    """``count`` matches of ``rule`` redacted at JSON Pointer ``path``."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of the record and its redactions sorted by path, then rule."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record``; the input is not modified."""
    config = _check_config(config)
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    found: list[Redaction] = []
    redacted = _walk_mapping(record, "", 1, config, found)
    return RedactionResult(redacted, tuple(sorted(found)))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON-lines record and return it as canonical single-line JSON."""
    config = _check_config(config)
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError("line is not valid JSON") from exc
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


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("line has a duplicate key")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"line holds non-finite number {name}")


def _pointer(parent: str, token: str | int) -> str:
    return parent + "/" + str(token).replace("~", "~0").replace("/", "~1")


def _is_sensitive(key: str, config: RedactionConfig) -> bool:
    compact = _NON_ALNUM.sub("", key.lower())
    return any(fragment in compact for fragment in config.sensitive_keys)


def _walk_mapping(
    mapping: Mapping[Any, Any], path: str, depth: int, config: RedactionConfig, found: list[Redaction]
) -> dict[str, Any]:
    if depth > config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth at {path or '/'}")
    result: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise LogRedactError(f"record keys must be strings at {path or '/'}")
        child = _pointer(path, key)
        if _is_sensitive(key, config):
            _check_value(value, child, depth, config)
            result[key] = config.placeholder
            found.append(Redaction(child, SENSITIVE_KEY_RULE, 1))
        else:
            result[key] = _walk_value(value, child, depth, config, found)
    return result


def _walk_value(value: Any, path: str, depth: int, config: RedactionConfig, found: list[Redaction]) -> Any:
    if isinstance(value, str):
        return _redact_string(value, path, config, found)
    if isinstance(value, Mapping):
        return _walk_mapping(value, path, depth + 1, config, found)
    if isinstance(value, list):
        if depth + 1 > config.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth at {path}")
        return [_walk_value(item, _pointer(path, index), depth + 1, config, found) for index, item in enumerate(value)]
    _check_scalar(value, path)
    return value


def _check_value(value: Any, path: str, depth: int, config: RedactionConfig) -> None:
    """Validate a value that will be replaced wholesale, so malformed input is never hidden."""
    _walk_value(value, path, depth, config, [])


def _check_scalar(value: Any, path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _redact_string(text: str, path: str, config: RedactionConfig, found: list[Redaction]) -> str:
    for rule, pattern in _STRING_RULES:
        text, hits = _apply_rule(text, pattern, config.placeholder)
        if hits:
            found.append(Redaction(path, rule, hits))
    return text


def _apply_rule(text: str, pattern: re.Pattern[str], placeholder: str) -> tuple[str, int]:
    hits = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal hits
        if match.group("secret") == placeholder:
            return match.group(0)
        hits += 1
        offset = match.start()
        start, end = match.span("secret")
        whole = match.group(0)
        return whole[: start - offset] + placeholder + whole[end - offset :]

    return pattern.sub(replace, text), hits

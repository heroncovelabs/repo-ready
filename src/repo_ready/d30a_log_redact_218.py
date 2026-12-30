"""Redact secrets from structured JSON log records (variant d30a-218).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with a list of what was redacted and where:

- the whole value of any key whose name looks secret (``password``,
  ``api_key``, ``Authorization``, ``sessionToken``, ...), plus any extra key
  fragments supplied through ``RedactionPolicy.extra_keys``;
- inside every string value: bearer tokens, AWS access key ids, GitHub tokens,
  email addresses, passwords embedded in URLs and inline credential
  assignments such as ``password=...``.

``redact_json_line(line)`` does the same for one serialized JSON log line and
re-serializes the result with sorted keys, so equal input always gives
byte-identical output. Malformed records raise ``LogRedactError`` without
echoing the offending value. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH_LIMIT = 256

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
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

_EXTRA_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_PLACEHOLDER = re.compile(r"[A-Za-z0-9_*#<>\[\]-]{1,64}")

# (rule, pattern); each pattern has a ``value`` group holding the secret part of the match.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer-token", re.compile(r"\b[Bb]earer\s+(?P<value>[A-Za-z0-9._~+/-]+=*)")),
    ("aws-access-key-id", re.compile(r"\b(?P<value>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github-token", re.compile(r"\b(?P<value>gh[oprsu]_[A-Za-z0-9]{36,})\b")),
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@", re.IGNORECASE)),
    ("email", re.compile(r"(?P<value>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b")),
    (
        "credential-assignment",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?key|passwd|password|pwd|secret|token)\s*[=:]\s*(?P<value>[^\s,;&\"']+)",
            re.IGNORECASE,
        ),
    ),
)


class LogRedactError(ValueError):
    """Raised when a log record, log line or policy is malformed."""


@dataclass(frozen=True)
class RedactionPolicy:
    """Configuration for a redaction pass."""

    extra_keys: tuple[str, ...] = ()
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.extra_keys, tuple):
            raise LogRedactError("extra_keys must be a tuple of strings")
        for key in self.extra_keys:
            if not isinstance(key, str) or not _EXTRA_KEY.fullmatch(key):
                raise LogRedactError("extra_keys entries must be 1-64 characters of [A-Za-z0-9_.-]")
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be 1-64 characters of [A-Za-z0-9_*#<>[]-]")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")

    def is_secret_key(self, key: str) -> bool:
        compact = _compact(key)
        fragments = _SECRET_KEY_FRAGMENTS + tuple(_compact(extra) for extra in self.extra_keys)
        return any(fragment in compact for fragment in fragments)


@dataclass(frozen=True)
class Redaction:
    """One rule that changed the value at ``path`` (``$.user.email``, ``$.tags[0]``)."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied, in traversal order."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def redact_text(text: str, policy: RedactionPolicy | None = None) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns inside ``text``; return the new text and the rules that fired."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    placeholder = _resolve(policy).placeholder
    rules: list[str] = []
    for rule, pattern in _TEXT_RULES:
        text, changed = _substitute(pattern, text, placeholder)
        if changed:
            rules.append(rule)
    return text, tuple(rules)


def redact_record(record: Mapping[str, object], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted copy of a JSON-compatible log ``record`` with keys sorted."""
    policy = _resolve(policy)
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    _validate(record, "$", 1, policy.max_depth)
    redactions: list[Redaction] = []
    redacted = _redact_mapping(record, "$", policy, redactions)
    return RedactionResult(redacted, tuple(redactions))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON log line and return it as compact JSON with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must be a single line without line breaks")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError("line is not valid JSON") from exc
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _resolve(policy: RedactionPolicy | None) -> RedactionPolicy:
    if policy is None:
        return RedactionPolicy()
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    return policy


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _substitute(pattern: re.Pattern[str], text: str, placeholder: str) -> tuple[str, bool]:
    changed = False

    def replace(match: re.Match[str]) -> str:
        nonlocal changed
        if match.group("value") == placeholder:
            return match.group(0)
        changed = True
        start, end = match.span("value")
        offset = match.start()
        whole = match.group(0)
        return whole[: start - offset] + placeholder + whole[end - offset :]

    return pattern.sub(replace, text), changed


def _child_path(path: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key)}]"


def _validate(value: object, path: str, depth: int, max_depth: int) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{path} must be a finite number")
        return
    if isinstance(value, (Mapping, list)):
        if depth > max_depth:
            raise LogRedactError(f"{path} exceeds max_depth {max_depth}")
        if isinstance(value, list):
            for index, item in enumerate(value):
                _validate(item, _child_path(path, index), depth + 1, max_depth)
            return
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise LogRedactError(f"{path} has a key that is not a non-empty string")
            _validate(item, _child_path(path, key), depth + 1, max_depth)
        return
    raise LogRedactError(f"{path} has unsupported type {type(value).__name__}")


def _redact(value: object, path: str, policy: RedactionPolicy, out: list[Redaction]) -> object:
    if isinstance(value, str):
        text, rules = redact_text(value, policy)
        out.extend(Redaction(path, rule) for rule in rules)
        return text
    if isinstance(value, list):
        return [_redact(item, _child_path(path, index), policy, out) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, policy, out)
    return value


def _redact_mapping(
    value: Mapping[str, object], path: str, policy: RedactionPolicy, out: list[Redaction]
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key in sorted(value):
        child = _child_path(path, key)
        if not policy.is_secret_key(key):
            result[key] = _redact(value[key], child, policy, out)
        else:
            result[key] = policy.placeholder
            if value[key] != policy.placeholder:
                out.append(Redaction(child, "secret-key"))
    return result


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in pairs:
        if key in result:
            raise LogRedactError("line has a duplicate key")
        result[key] = item
    return result


def _reject_constant(name: str) -> object:
    raise LogRedactError("line must not contain NaN or Infinity")

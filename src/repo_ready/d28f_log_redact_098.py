"""Redact secrets from structured JSON log records (variant d28f-098).

``redact_record(record)`` walks a JSON-compatible mapping and returns a
redacted copy plus a report of what was masked:

- values under secret-named keys (``password``, ``apiKey``, ``Authorization``,
  ``session_id``, ...) are replaced wholesale, whatever their type;
- inside every other string, bearer tokens, well-known API key shapes (AWS,
  GitHub, Slack, ``sk-`` keys, Google), credentials embedded in URLs,
  ``password=...`` style pairs and email addresses are masked in place.

``redact_json_line`` and ``redact_json_lines`` apply the same rules to JSON
Lines text and re-serialise each record with sorted keys, so output is
byte-for-byte deterministic. Error messages name the offending path or line but
never echo record contents. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_SENSITIVE_KEY_FRAGMENTS",
    "REDACTED",
    "LogRedactError",
    "RedactionHit",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
DEFAULT_SENSITIVE_KEY_FRAGMENTS = frozenset(
    {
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
    }
)

_FRAGMENT_SHAPE = re.compile(r"^[a-z0-9]+$")

# (rule, pattern) applied to free-text strings in order. Each pattern exposes a ``value``
# group: the part that is masked. URL credentials run before emails so ``user:pass@host``
# is not half-matched as an address, and bearer tokens run before credential pairs so
# ``token: Bearer abc`` masks the token rather than the scheme word.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credential", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@", re.IGNORECASE)),
    ("bearer-token", re.compile(r"\bbearer\s+(?P<value>[A-Za-z0-9._~+/-]+=*)", re.IGNORECASE)),
    (
        "credential-pair",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?key|passwd|password|pwd|secret|token)\s*[=:]\s*(?P<value>[^\s,;&\"']+)",
            re.IGNORECASE,
        ),
    ),
    (
        "api-key",
        re.compile(
            r"(?P<value>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
            r"|\bgh[oprsu]_[A-Za-z0-9]{36,}\b"
            r"|\bxox[abposr]-[A-Za-z0-9-]{10,}"
            r"|\bsk-[A-Za-z0-9_-]{20,}"
            r"|\bAIza[0-9A-Za-z_-]{35})"
        ),
    ),
    ("email", re.compile(r"(?P<value>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)")),
)

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


class LogRedactError(ValueError):
    """Raised for invalid policies, malformed records and unparsable log lines."""


@dataclass(frozen=True)
class RedactionPolicy:
    """How to redact: the replacement ``mask``, secret key fragments and nesting limit."""

    mask: str = REDACTED
    sensitive_key_fragments: frozenset[str] = DEFAULT_SENSITIVE_KEY_FRAGMENTS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.mask, str) or not self.mask:
            raise LogRedactError("mask must be a non-empty string")
        if not isinstance(self.sensitive_key_fragments, frozenset):
            raise LogRedactError("sensitive_key_fragments must be a frozenset of strings")
        for fragment in self.sensitive_key_fragments:
            if not isinstance(fragment, str) or not _FRAGMENT_SHAPE.match(fragment):
                raise LogRedactError("sensitive_key_fragments must be non-empty lower-case alphanumeric strings")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")

    def is_sensitive_key(self, key: str) -> bool:
        compact = "".join(ch for ch in key.lower() if ch.isalnum())
        return any(fragment in compact for fragment in self.sensitive_key_fragments)


@dataclass(frozen=True, order=True)
class RedactionHit:
    """``count`` redactions by ``rule`` at ``path`` (an RFC 6901 JSON pointer)."""

    path: str
    rule: str
    count: int = 1


@dataclass(frozen=True)
class RedactionResult:
    """The redacted record (keys sorted) and its hits, sorted by path then rule."""

    record: dict[str, JsonValue]
    hits: tuple[RedactionHit, ...] = field(default=())

    @property
    def redacted(self) -> bool:
        return bool(self.hits)


def redact_record(record: Mapping[str, object], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted copy of ``record``; the input is never mutated."""
    policy = RedactionPolicy() if policy is None else policy
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    hits: list[RedactionHit] = []
    redacted = _redact_mapping(record, "", 1, policy, hits)
    return RedactionResult(redacted, tuple(sorted(hits)))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON object line and re-serialise it compactly with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("line is not a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_json_lines(text: str, policy: RedactionPolicy | None = None) -> tuple[str, ...]:
    """Redact JSON Lines ``text``, skipping blank lines; errors name the 1-based line."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    redacted: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            redacted.append(redact_json_line(line, policy))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return tuple(redacted)


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite number {name}")


def _pointer(parent: str, token: str | int) -> str:
    return f"{parent}/{str(token).replace('~', '~0').replace('/', '~1')}"


def _redact_mapping(
    mapping: Mapping[object, object], path: str, depth: int, policy: RedactionPolicy, hits: list[RedactionHit]
) -> dict[str, JsonValue]:
    if depth > policy.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {policy.max_depth} at {path or '/'}")
    for key in mapping:
        if not isinstance(key, str):
            raise LogRedactError(f"non-string key at {path or '/'}")
    result: dict[str, JsonValue] = {}
    for key in sorted(mapping):  # type: ignore[type-var]  # keys checked to be str above
        child = _pointer(path, key)
        value = mapping[key]
        if policy.is_sensitive_key(key):
            _validate(value, child, depth + 1, policy)
            result[key] = policy.mask
            hits.append(RedactionHit(child, "sensitive-key"))
        else:
            result[key] = _redact_value(value, child, depth + 1, policy, hits)
    return result


def _redact_value(
    value: object, path: str, depth: int, policy: RedactionPolicy, hits: list[RedactionHit]
) -> JsonValue:
    if value is None or isinstance(value, (bool, int)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return value
    if isinstance(value, str):
        return _redact_text(value, path, policy, hits)
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth, policy, hits)
    if isinstance(value, (list, tuple)):
        if depth > policy.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {policy.max_depth} at {path}")
        return [_redact_value(item, _pointer(path, index), depth + 1, policy, hits) for index, item in enumerate(value)]
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _validate(value: object, path: str, depth: int, policy: RedactionPolicy) -> None:
    """Check a value that is masked wholesale is still well-formed JSON data."""
    _redact_value(value, path, depth, policy, [])


def _redact_text(text: str, path: str, policy: RedactionPolicy, hits: list[RedactionHit]) -> str:
    for rule, pattern in _TEXT_RULES:
        count = 0

        def mask(match: re.Match[str]) -> str:
            nonlocal count
            if match["value"] == policy.mask:
                return match[0]
            count += 1
            start, end = match.span("value")
            offset = match.start()
            whole = match[0]
            return whole[: start - offset] + policy.mask + whole[end - offset :]

        text = pattern.sub(mask, text)
        if count:
            hits.append(RedactionHit(path, rule, count))
    return text

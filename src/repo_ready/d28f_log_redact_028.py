"""Redact secrets from structured JSON log records (variant d28f-028).

``redact_record(record)`` walks a JSON-compatible mapping and returns a
redacted copy plus the list of redactions it made:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``session_token``, ...) are replaced wholesale;
- inside every other string, bearer tokens, well-known API key shapes,
  credentials embedded in URLs, ``key=value`` credential assignments and email
  addresses are replaced in place.

``redact_json_line`` and ``redact_json_lines`` apply the same rules to JSON
Lines input and emit canonical JSON (sorted keys, compact separators), so the
output is byte-for-byte deterministic. Malformed input raises
``LogRedactError``. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"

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

# (rule, pattern) applied to string values in order. Each pattern either has a
# ``keep`` group, preserved verbatim before the placeholder, or is replaced whole.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credential", re.compile(r"(?P<keep>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(?=@)", re.IGNORECASE)),
    ("bearer-token", re.compile(r"(?P<keep>\bbearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)),
    (
        "api-key",
        re.compile(
            r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}|gh[oprsu]_[A-Za-z0-9]{36,}|xox[abposr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,})\b"
        ),
    ),
    (
        "credential-assignment",
        re.compile(
            r"(?P<keep>\b(?:api[_-]?key|access[_-]?key|password|passwd|secret|token)\s*[:=]\s*)[^\s,;&\"']+",
            re.IGNORECASE,
        ),
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
)


class LogRedactError(ValueError):
    """Raised when a log record or redaction option is malformed."""


@dataclass(frozen=True)
class Redaction:
    """One redaction: the JSON Pointer of the value and the rule that fired."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionPolicy:
    """Options for ``redact_record``.

    ``extra_secret_keys`` adds key names (compared after lower-casing and
    dropping non-alphanumerics) whose values are always redacted.
    ``max_depth`` bounds container nesting; deeper records are rejected.
    """

    placeholder: str = REDACTED
    extra_secret_keys: frozenset[str] = field(default_factory=frozenset)
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-empty string")
        if any(ch in self.placeholder for ch in "\r\n"):
            raise LogRedactError("placeholder must be a single line")
        if isinstance(self.extra_secret_keys, str) or not isinstance(self.extra_secret_keys, Iterable):
            raise LogRedactError("extra_secret_keys must be a collection of strings")
        keys = frozenset(self.extra_secret_keys)
        for key in keys:
            if not isinstance(key, str) or not _compact(key):
                raise LogRedactError(f"invalid secret key name: {key!r}")
        object.__setattr__(self, "extra_secret_keys", frozenset(_compact(key) for key in keys))
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record (keys sorted) and its redactions in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def _compact(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _is_secret_key(key: str, policy: RedactionPolicy) -> bool:
    compact = _compact(key)
    return compact in policy.extra_secret_keys or any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def redact_text(text: str, placeholder: str = REDACTED) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns inside ``text``; return the new text and the rules that fired."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(placeholder, str) or not placeholder:
        raise LogRedactError("placeholder must be a non-empty string")
    rules: list[str] = []
    for rule, pattern in _TEXT_RULES:
        replaced = False

        def replace(match: re.Match[str]) -> str:
            nonlocal replaced
            keep = match.groupdict().get("keep") or ""
            if match.group(0)[len(keep) :].startswith(placeholder):
                return match.group(0)  # already redacted by an earlier rule
            replaced = True
            return keep + placeholder

        text = pattern.sub(replace, text)
        if replaced:
            rules.append(rule)
    return text, tuple(rules)


def _redact_value(value: Any, path: str, depth: int, policy: RedactionPolicy, hits: list[Redaction]) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return value
    if isinstance(value, str):
        redacted, rules = redact_text(value, policy.placeholder)
        hits.extend(Redaction(path, rule) for rule in rules)
        return redacted
    if depth >= policy.max_depth:
        raise LogRedactError(f"record nested deeper than {policy.max_depth} at {path or '/'}")
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, policy, hits)
    if isinstance(value, (list, tuple)):
        return [
            _redact_value(item, _pointer(path, index), depth + 1, policy, hits) for index, item in enumerate(value)
        ]
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")


def _redact_mapping(
    mapping: Mapping[Any, Any], path: str, depth: int, policy: RedactionPolicy, hits: list[Redaction]
) -> dict[str, Any]:
    for key in mapping:
        if not isinstance(key, str):
            raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
    result: dict[str, Any] = {}
    for key in sorted(mapping):
        value = mapping[key]
        child = _pointer(path, key)
        if value is not None and _is_secret_key(key, policy):
            # Still validate the value so malformed records never slip through.
            _redact_value(value, child, depth, policy, [])
            result[key] = policy.placeholder
            hits.append(Redaction(child, "secret-key"))
        else:
            result[key] = _redact_value(value, child, depth, policy, hits)
    return result


def redact_record(record: Mapping[str, Any], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted, key-sorted copy of a JSON-compatible log ``record``."""
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    if policy is None:
        policy = RedactionPolicy()
    elif not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    hits: list[Redaction] = []
    redacted = _redact_mapping(record, "", 1, policy, hits)
    return RedactionResult(redacted, tuple(hits))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite number {name}")


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Parse one JSON object log line, redact it and return canonical JSON."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg} at column {exc.colno}") from None
    if not isinstance(record, dict):
        raise LogRedactError("log line must be a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def redact_json_lines(lines: Iterable[str], policy: RedactionPolicy | None = None) -> list[str]:
    """Redact JSON Lines input in order, skipping blank lines.

    Errors are re-raised with the 1-based line number of the offending line.
    """
    if isinstance(lines, str) or not isinstance(lines, Iterable):
        raise LogRedactError("lines must be an iterable of strings")
    output: list[str] = []
    for number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        try:
            output.append(redact_json_line(line, policy))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return output

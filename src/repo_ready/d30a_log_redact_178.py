"""Redact secrets from structured JSON log records (variant d30a-178).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted deep copy plus a report of what changed:

- every string leaf below a secret-named key (``password``, ``api_key``,
  ``Authorization``, ``clientSecret``, ...) is replaced by ``[REDACTED]``;
  numbers, booleans and ``null`` are kept because they carry no credential;
- inside every other string, ``Bearer`` tokens, well-known API
  key shapes (AWS, GitHub, Slack, ``sk-`` keys), ``password=...`` style
  assignments, passwords embedded in URLs and email addresses are replaced.

``redact_json_line(line)`` does the same for one serialized JSON object and
returns canonical JSON (sorted keys, compact separators). ``redact_records``
handles a sequence of records.

Input is validated strictly: records must be ``dict`` objects with ``str`` keys
whose values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` or ``dict``, nested no deeper than ``max_depth``. Error messages name
the offending location but never echo values. Output is deterministic: keys
are emitted in sorted order, rules always run in the same order, and the
report lists paths in traversal order. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "RULES",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

SENSITIVE_KEY_RULE = "sensitive-key"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_KEY_FRAGMENTS = (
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

_NOT_REDACTED = r"(?!\[REDACTED\])"

# (rule, pattern, replacement) applied to every string value, in this order.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url-credentials",
        re.compile(rf"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:){_NOT_REDACTED}[^\s/@]+@", re.IGNORECASE),
        rf"\g<1>{REDACTED}@",
    ),
    (
        "bearer-token",
        re.compile(r"\b(Bearer)\s+[A-Za-z0-9\-._~+/]{8,}=*", re.IGNORECASE),
        rf"\g<1> {REDACTED}",
    ),
    (
        "api-key",
        re.compile(
            r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|gh[oprsu]_[A-Za-z0-9]{36,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}"
            r"|sk-[A-Za-z0-9_-]{20,})\b"
        ),
        REDACTED,
    ),
    (
        "credential-assignment",
        re.compile(
            r"\b((?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\s*[=:]\s*)"
            rf"{_NOT_REDACTED}[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        rf"\g<1>{REDACTED}",
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED,
    ),
)

RULES: tuple[str, ...] = (SENSITIVE_KEY_RULE,) + tuple(rule for rule, _, _ in _TEXT_RULES)


class LogRedactError(ValueError):
    """Raised when a log record or redaction option is malformed."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of one record and a report of the redactions made.

    ``redacted_paths`` holds the RFC 6901 JSON pointer of every changed string
    leaf, in traversal order (keys sorted). ``rule_counts`` holds
    ``(rule, count)`` pairs for every rule that fired, in ``RULES`` order.
    """

    record: dict[str, object]
    redacted_paths: tuple[str, ...]
    rule_counts: tuple[tuple[str, int], ...]

    @property
    def changed(self) -> bool:
        return bool(self.redacted_paths)


def redact_text(text: str) -> tuple[str, tuple[tuple[str, int], ...]]:
    """Redact secret patterns in ``text``; return the new text and per-rule counts."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a str")
    counts: list[tuple[str, int]] = []
    for rule, pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        if count:
            counts.append((rule, count))
    return text, tuple(counts)


def redact_record(record: dict[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Return a redacted deep copy of ``record`` together with a redaction report."""
    _check_max_depth(max_depth)
    if not isinstance(record, dict):
        raise LogRedactError("record must be a dict")
    walker = _Walker(max_depth)
    redacted = walker.visit(record, "", 1, False)
    assert isinstance(redacted, dict)
    counts = tuple((rule, walker.counts[rule]) for rule in RULES if rule in walker.counts)
    return RedactionResult(redacted, tuple(walker.paths), counts)


def redact_records(
    records: Sequence[dict[str, object]], *, max_depth: int = DEFAULT_MAX_DEPTH
) -> tuple[RedactionResult, ...]:
    """Redact every record of a list or tuple, keeping input order."""
    if not isinstance(records, (list, tuple)):
        raise LogRedactError("records must be a list or tuple")
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, max_depth=max_depth))
        except LogRedactError as exc:
            raise LogRedactError(f"records[{index}]: {exc}") from None
    return tuple(results)


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Redact one serialized JSON object and return it as canonical compact JSON."""
    _check_max_depth(max_depth)
    if not isinstance(line, str):
        raise LogRedactError("line must be a str")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class _Walker:
    def __init__(self, max_depth: int) -> None:
        self.max_depth = max_depth
        self.paths: list[str] = []
        self.counts: dict[str, int] = {}

    def visit(self, value: object, path: str, depth: int, sensitive: bool) -> object:
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"{_label(path)} must be a finite number")
            return value
        if isinstance(value, str):
            return self._visit_text(value, path, sensitive)
        if not isinstance(value, (dict, list)):
            raise LogRedactError(f"{_label(path)} has unsupported type {type(value).__name__}")
        if depth > self.max_depth:
            raise LogRedactError(f"{_label(path)} exceeds max_depth {self.max_depth}")
        if isinstance(value, list):
            return [self.visit(item, f"{path}/{index}", depth + 1, sensitive) for index, item in enumerate(value)]
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"{_label(path)} has a non-string key")
        return {
            key: self.visit(value[key], f"{path}/{_escape(key)}", depth + 1, sensitive or _is_secret_key(key))
            for key in sorted(value)
        }

    def _visit_text(self, text: str, path: str, sensitive: bool) -> str:
        if sensitive:
            if text == REDACTED:
                return text
            self._record(path, ((SENSITIVE_KEY_RULE, 1),))
            return REDACTED
        redacted, counts = redact_text(text)
        if counts:
            self._record(path, counts)
        return redacted

    def _record(self, path: str, counts: tuple[tuple[str, int], ...]) -> None:
        self.paths.append(path)
        for rule, count in counts:
            self.counts[rule] = self.counts.get(rule, 0) + count


def _is_secret_key(key: str) -> bool:
    compact = "".join(char for char in key.lower() if char.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _label(path: str) -> str:
    return f"value at {path!r}" if path else "record"


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise LogRedactError("max_depth must be a positive int")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise LogRedactError(f"duplicate key {key!r} in JSON object")
        obj[key] = value
    return obj


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not allowed")

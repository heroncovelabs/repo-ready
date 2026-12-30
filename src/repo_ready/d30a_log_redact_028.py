"""Deterministically redact secrets and personal identifiers from log records.

Public API:

- ``redact_text(text)`` redacts a single string and returns the new string.
- ``redact_log_record(record)`` walks a structured record (a mapping of str
  keys to JSON-compatible values) and returns a ``RedactedRecord`` holding the
  redacted copy plus a ``RedactionReport`` of how many times each rule fired.
- ``redact_json_line(line)`` parses one JSON object, redacts it and returns a
  canonical JSON string (sorted keys, compact separators).

Redacted items:

- bearer tokens (``Bearer <token>``);
- well-known API key and token shapes (``sk-``, ``AKIA``, ``ghp_``, ``xox*-``);
- credentials embedded in URLs (``scheme://user:password@host``);
- ``key=value`` / ``"key": "value"`` pairs whose key names a secret;
- email addresses;
- values of structured record fields whose key names a secret.

Only the Python standard library is used. Results are fully deterministic:
rules run in a fixed order and the report lists rules sorted by name.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "REDACTED",
    "MAX_DEPTH",
    "RedactedRecord",
    "RedactionReport",
    "redact_json_line",
    "redact_log_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a field as secret.
_SECRET_FIELD_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")

_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("api-key-shape", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
)
_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(r"(?P<pre>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?P<key>[A-Za-z0-9_.-]*(?:password|passwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key)[A-Za-z0-9_.-]*)"
    r"(?P<sep>[\"']?\s*[:=]\s*)"
    r"(?P<quote>[\"']?)(?P<value>[^\"'\s,;&]+)(?P=quote)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactionReport:
    """Per-rule counts of redactions, sorted by rule name; zero counts are omitted."""

    counts: tuple[tuple[str, int], ...] = ()

    @property
    def total(self) -> int:
        return sum(count for _, count in self.counts)

    def count(self, rule: str) -> int:
        return dict(self.counts).get(rule, 0)


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted copy of a structured record together with its report."""

    record: dict[str, Any]
    report: RedactionReport


class _Counter:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def add(self, rule: str, n: int = 1) -> None:
        if n:
            self._counts[rule] = self._counts.get(rule, 0) + n

    def report(self) -> RedactionReport:
        return RedactionReport(tuple(sorted(self._counts.items())))


def _sub_counted(pattern: re.Pattern[str], rule: str, text: str, counter: _Counter,
                 repl: Callable[[re.Match[str]], str] | str) -> str:
    hits = 0

    def wrap(match: re.Match[str]) -> str:
        nonlocal hits
        replacement = repl(match) if callable(repl) else repl
        if replacement != match.group(0):
            hits += 1
        return replacement

    result = pattern.sub(wrap, text)
    counter.add(rule, hits)
    return result


def _redact_text(text: str, counter: _Counter) -> str:
    text = _sub_counted(_BEARER, "bearer-token", text, counter, f"Bearer {REDACTED}")
    for rule, pattern in _TOKEN_SHAPES:
        text = _sub_counted(pattern, rule, text, counter, REDACTED)
    text = _sub_counted(
        _URL_CREDENTIALS, "url-credentials", text, counter,
        lambda m: m.group("pre") + REDACTED if m.group("value") != REDACTED else m.group(0),
    )

    def key_value(m: re.Match[str]) -> str:
        if m.group("value") == REDACTED:
            return m.group(0)
        return f"{m.group('key')}{m.group('sep')}{m.group('quote')}{REDACTED}{m.group('quote')}"

    text = _sub_counted(_KEY_VALUE, "key-value-secret", text, counter, key_value)
    text = _sub_counted(_EMAIL, "email-address", text, counter, REDACTED)
    return text


def _validate_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with secrets and email addresses replaced by ``[REDACTED]``."""
    return _redact_text(_validate_text(text, "text"), _Counter())


def _is_secret_field(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_FIELD_FRAGMENTS)


def _redact_value(value: object, path: str, depth: int, counter: _Counter) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}")
        return value
    if isinstance(value, str):
        return _redact_text(value, counter)
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, counter)
    if isinstance(value, list | tuple):
        return [_redact_value(item, f"{path}[{i}]", depth + 1, counter) for i, item in enumerate(value)]
    raise TypeError(f"unsupported value type at {path}: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], path: str, depth: int, counter: _Counter) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}, at {path or '<root>'}")
    for key in sorted(record, key=lambda k: str(k)):
        value = record[key]
        child_path = f"{path}.{key}" if path else str(key)
        if value is not None and _is_secret_field(str(key)):
            counter.add("secret-field")
            out[str(key)] = REDACTED
        else:
            out[str(key)] = _redact_value(value, child_path, depth, counter)
    return out


def redact_log_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Return a redacted copy of a structured log record.

    Raises ``TypeError`` for a non-mapping record, non-str keys, or values that
    are not JSON-compatible (str, int, finite float, bool, None, list, tuple,
    mapping). Raises ``ValueError`` for non-finite floats or nesting deeper
    than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counter = _Counter()
    redacted = _redact_mapping(record, "", 0, counter)
    return RedactedRecord(record=redacted, report=counter.report())


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name!r} is not allowed")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text and return canonical JSON text.

    The output has sorted keys and compact separators. Raises ``TypeError`` if
    ``line`` is not a str and ``ValueError`` if it is not a single JSON object
    (including invalid JSON, duplicate keys, or NaN/Infinity literals).
    """
    text = _validate_text(line, "line")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    redacted = redact_log_record(parsed).record
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"))

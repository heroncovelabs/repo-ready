"""Deterministic redaction of secrets and e-mail addresses in JSON log records.

Variant d30b-068 of the ``log_redact`` utility.

- ``redact_text(text)`` replaces bearer tokens, ``key=value`` / ``key: value``
  credentials (API keys, passwords, secrets, tokens), well-known token shapes
  (``sk-``, ``ghp_``-style GitHub, ``xoxb-``-style Slack, ``AKIA`` AWS key ids)
  and e-mail addresses in a string.
- ``redact_record(record)`` walks a JSON-like structure. Values stored under
  secret-named keys (``password``, ``api_key``, ``Authorization``, ...) are
  replaced wholesale; every string is passed through ``redact_text``.
- ``redact_json_line(line)`` and ``redact_json_lines(text)`` parse one or many
  JSON object records and return them serialized with sorted keys, so the
  output is byte-for-byte stable for equal input.

Every public function validates its arguments before use: wrong types raise
``TypeError``; malformed content (bad JSON, non-object records, non-finite
floats, excessive nesting) raises ``LogRedactError``, a ``ValueError``
subclass. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "LogRedactError",
    "RedactionReport",
    "RedactionRule",
    "RULES",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[EMAIL]"
MAX_DEPTH = 64

JsonValue = Union[None, bool, int, float, str, list, dict]

_NOT_ALREADY_REDACTED = r"(?!\[REDACTED\]|\[EMAIL\])"


class LogRedactError(ValueError):
    """Raised for malformed log content (bad JSON, non-object records, bad nesting)."""


@dataclass(frozen=True)
class RedactionRule:
    """A named text pattern and the replacement applied to each match.

    ``replacement`` is a plain string or a callable taking a ``re.Match``.
    """

    name: str
    pattern: re.Pattern[str]
    replacement: object


@dataclass(frozen=True)
class RedactionReport:
    """Per-rule match counts, sorted by rule name. Rules with zero matches are omitted."""

    counts: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total(self) -> int:
        """Total number of redactions across all rules."""
        return sum(count for _, count in self.counts)

    def count(self, rule_name: str) -> int:
        """Return the number of redactions made by ``rule_name`` (0 if none)."""
        for name, value in self.counts:
            if name == rule_name:
                return value
        return 0


def _keep_prefix(match: re.Match[str]) -> str:
    return f"{match.group(1)}{match.group(2)}{match.group(3)}{REDACTED}"


def _keep_bearer(match: re.Match[str]) -> str:
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


# Order matters: token shapes and bearer tokens are handled before generic
# key=value credentials, and e-mail addresses last, so a password that happens
# to be an e-mail address is redacted once, as a credential.
RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        "token_shape",
        re.compile(
            r"(?<![A-Za-z0-9])"
            r"(?:sk-[A-Za-z0-9_-]{16,}"
            r"|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,}"
            r"|AKIA[0-9A-Z]{16})"
            r"(?![A-Za-z0-9])"
        ),
        REDACTED,
    ),
    RedactionRule(
        "bearer_token",
        re.compile(r"(?<![A-Za-z0-9])(Bearer)(\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
        _keep_bearer,
    ),
    RedactionRule(
        "credential_assignment",
        re.compile(
            r"(?<![A-Za-z0-9])"
            r"((?:x[-_])?api[-_]?key|access[-_]?token|refresh[-_]?token|client[-_]?secret"
            r"|secret|password|passwd|token)"
            r"(\s*[:=]\s*)(['\"]?)"
            + _NOT_ALREADY_REDACTED
            + r"[^\s'\",;&}]+",
            re.IGNORECASE,
        ),
        _keep_prefix,
    ),
    RedactionRule(
        "email",
        re.compile(
            r"(?<![A-Za-z0-9._%+-])"
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
            r"(?![A-Za-z0-9-])"
        ),
        REDACTED_EMAIL,
    ),
)

_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "id_token",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "session_token",
        "token",
        "x_api_key",
    }
)
_SENSITIVE_KEY_RULE = "sensitive_key"


def _check_text(value: object, argument: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{argument} must be str, not {type(value).__name__}")
    return value


def _apply_rules(text: str, counts: dict[str, int]) -> str:
    for rule in RULES:
        text, n = rule.pattern.subn(rule.replacement, text)  # type: ignore[arg-type]
        if n:
            counts[rule.name] = counts.get(rule.name, 0) + n
    return text


def _report(counts: Mapping[str, int]) -> RedactionReport:
    return RedactionReport(counts=tuple(sorted((name, n) for name, n in counts.items() if n)))


def redact_text(text: str) -> tuple[str, RedactionReport]:
    """Redact credentials and e-mail addresses in ``text``.

    Returns the redacted text and a report of what was replaced.
    """
    text = _check_text(text, "text")
    counts: dict[str, int] = {}
    result = _apply_rules(text, counts)
    return result, _report(counts)


def _redact_value(value: object, depth: int, counts: dict[str, int]) -> JsonValue:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite float values are not valid JSON")
        return value
    if isinstance(value, str):
        return _apply_rules(value, counts)
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1, counts)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, depth + 1, counts) for item in value]
    raise TypeError(f"unsupported value type in record: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], depth: int, counts: dict[str, int]) -> dict[str, JsonValue]:
    out: dict[str, JsonValue] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}")
        if key.lower().replace("-", "_") in _SENSITIVE_KEYS:
            counts[_SENSITIVE_KEY_RULE] = counts.get(_SENSITIVE_KEY_RULE, 0) + 1
            out[key] = REDACTED
        else:
            out[key] = _redact_value(value, depth, counts)
    return out


def redact_record(record: Mapping[str, object]) -> tuple[dict[str, JsonValue], RedactionReport]:
    """Redact a structured log record (a mapping with string keys).

    Values under secret-named keys are replaced with ``REDACTED``; all other
    strings, including nested ones, are passed through ``redact_text``.
    The input is not modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counts: dict[str, int] = {}
    result = _redact_mapping(record, 1, counts)
    return result, _report(counts)


def redact_json_line(line: str) -> tuple[str, RedactionReport]:
    """Redact one JSON object record given as a string.

    The output is compact JSON with sorted keys. Raises ``LogRedactError`` if
    the line is not valid JSON or is not a JSON object.
    """
    line = _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON log record: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log record must be a JSON object, not {type(parsed).__name__}")
    redacted, report = redact_record(parsed)
    try:
        serialized = json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise LogRedactError(f"cannot serialize redacted record: {exc}") from exc
    return serialized, report


def redact_json_lines(text: str) -> tuple[tuple[str, ...], RedactionReport]:
    """Redact newline-separated JSON object records.

    Blank (whitespace-only) lines are skipped. Returns the redacted records in
    input order and the combined report. Any malformed line raises
    ``LogRedactError`` naming its 1-based line number.
    """
    text = _check_text(text, "text")
    out: list[str] = []
    counts: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            serialized, report = redact_json_line(line)
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from exc
        out.append(serialized)
        for name, n in report.counts:
            counts[name] = counts.get(name, 0) + n
    return tuple(out), _report(counts)

"""Deterministic redaction of secrets and personal identifiers in JSON logs.

The module is stdlib-only.  It offers three entry points:

- ``redact_text`` applies the redaction rules to one string;
- ``redact_record`` walks a JSON-like mapping (dicts, lists, tuples, strings,
  ints, finite floats, bools and None), redacting string values and replacing
  the value of any sensitive key (``password``, ``token``, ...) entirely;
- ``redact_json_line`` parses one JSON object from a log line and returns it
  re-serialised with sorted keys and compact separators.

Rules are applied in a fixed order, so the same input always yields the same
output and the same per-rule counts.  Invalid input raises
``LogRedactError`` (a ``ValueError``) whose message names the problem but never
echoes the offending value.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_RULES",
    "MAX_DEPTH",
    "REDACTED",
    "RedactionReport",
    "RedactionRule",
    "LogRedactError",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32
SENSITIVE_KEY_RULE = "sensitive_key"

# Normalised (lower-case, '-' replaced by '_') key names whose values are
# always replaced, whatever their type.
SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "client_secret",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "token",
    }
)


class LogRedactError(ValueError):
    """Raised when a redaction input has the wrong type or an invalid shape."""


@dataclass(frozen=True)
class RedactionRule:
    """A named regular expression and the text that replaces each match."""

    name: str
    pattern: re.Pattern[str]
    replacement: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LogRedactError("rule name must be a non-empty string")
        if not isinstance(self.pattern, re.Pattern):
            raise LogRedactError("rule pattern must be a compiled regular expression")
        if not isinstance(self.replacement, str):
            raise LogRedactError("rule replacement must be a string")


@dataclass(frozen=True)
class RedactionReport:
    """Redacted output plus the number of replacements made per rule.

    ``counts`` holds one ``(rule_name, count)`` pair per rule, in rule order,
    zero counts included.
    """

    value: Any
    counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        """Total number of replacements across all rules."""
        return sum(count for _, count in self.counts)


DEFAULT_RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        "url_credentials",
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@"),
        r"\1" + REDACTED + "@",
    ),
    RedactionRule(
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+(?!\[REDACTED)[A-Za-z0-9._~+/-]+=*"),
        "Bearer " + REDACTED,
    ),
    RedactionRule(
        "key_prefixed_token",
        re.compile(
            r"\b(?:"
            + "AK"
            + "IA[0-9A-Z]{16}"
            + "|gh" "p_[A-Za-z0-9]{20,}"
            + "|xox" "b-[A-Za-z0-9-]{10,}"
            + "|s" "k-[A-Za-z0-9_-]{16,}"
            + r")"
        ),
        REDACTED,
    ),
    RedactionRule(
        "credential_assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|client[_-]?secret|secret"
            r"|password|passwd)([\"']?\s*[:=]\s*[\"']?)(?!\[REDACTED)[^\s\"',;&]{6,}"
        ),
        r"\1\2" + REDACTED,
    ),
    RedactionRule(
        "email_address",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        REDACTED_EMAIL,
    ),
)


def _check_rules(rules: object) -> tuple[RedactionRule, ...]:
    if not isinstance(rules, tuple) or not all(
        isinstance(rule, RedactionRule) for rule in rules
    ):
        raise LogRedactError("rules must be a tuple of RedactionRule")
    names = [rule.name for rule in rules]
    if len(set(names)) != len(names):
        raise LogRedactError("rule names must be unique")
    if SENSITIVE_KEY_RULE in names:
        raise LogRedactError("rule name is reserved")
    return rules


def _apply_rules(text: str, rules: tuple[RedactionRule, ...], counts: dict[str, int]) -> str:
    for rule in rules:
        text, n = rule.pattern.subn(rule.replacement, text)
        counts[rule.name] += n
    return text


def _ordered_counts(rules: tuple[RedactionRule, ...], counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
    names = [rule.name for rule in rules]
    if SENSITIVE_KEY_RULE in counts:
        names.append(SENSITIVE_KEY_RULE)
    return tuple((name, counts[name]) for name in names)


def _fresh_counts(rules: tuple[RedactionRule, ...]) -> dict[str, int]:
    return {rule.name: 0 for rule in rules}


def redact_text(text: str, rules: tuple[RedactionRule, ...] = DEFAULT_RULES) -> RedactionReport:
    """Redact secrets and e-mail addresses in one string.

    ``value`` in the result is the redacted string.
    """
    if not isinstance(text, str):
        raise LogRedactError("text must be a str")
    rules = _check_rules(rules)
    counts = _fresh_counts(rules)
    redacted = _apply_rules(text, rules, counts)
    return RedactionReport(redacted, _ordered_counts(rules, counts))


def _is_sensitive_key(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in SENSITIVE_KEYS


def _check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds maximum depth {MAX_DEPTH}")


def _redact_value(value: object, rules: tuple[RedactionRule, ...], counts: dict[str, int], depth: int) -> Any:
    """Redact one value found at nesting level ``depth`` (root record is 1)."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record contains a non-finite float")
        return value
    if isinstance(value, str):
        return _apply_rules(value, rules, counts)
    if isinstance(value, Mapping):
        return _redact_mapping(value, rules, counts, depth)
    if isinstance(value, list | tuple):
        _check_depth(depth)
        return [_redact_value(item, rules, counts, depth + 1) for item in value]
    raise LogRedactError(f"unsupported value type in record: {type(value).__name__}")


def _redact_mapping(record: Mapping[Any, Any], rules: tuple[RedactionRule, ...], counts: dict[str, int], depth: int) -> dict[str, Any]:
    _check_depth(depth)
    out: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise LogRedactError("record keys must be strings")
        if _is_sensitive_key(key):
            if value is not None:
                counts[SENSITIVE_KEY_RULE] = counts.get(SENSITIVE_KEY_RULE, 0) + 1
                out[key] = REDACTED
            else:
                out[key] = None
            continue
        out[key] = _redact_value(value, rules, counts, depth + 1)
    return out


def redact_record(record: Mapping[str, Any], rules: tuple[RedactionRule, ...] = DEFAULT_RULES) -> RedactionReport:
    """Redact a JSON-like log record without modifying the input.

    ``value`` in the result is a new dict with the same key order.  Values under
    sensitive keys are replaced with ``"[REDACTED]"`` (``None`` stays ``None``).
    """
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    rules = _check_rules(rules)
    counts = _fresh_counts(rules)
    counts[SENSITIVE_KEY_RULE] = 0
    redacted = _redact_mapping(record, rules, counts, 1)
    return RedactionReport(redacted, _ordered_counts(rules, counts))


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"log line contains non-standard JSON constant {name}")


def redact_json_line(line: str, rules: tuple[RedactionRule, ...] = DEFAULT_RULES) -> RedactionReport:
    """Parse one JSON object log line and return it redacted.

    ``value`` in the result is the canonical serialisation: sorted keys,
    compact separators, ``allow_nan`` disabled, no trailing newline.
    """
    if not isinstance(line, str):
        raise LogRedactError("line must be a str")
    rules = _check_rules(rules)
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise LogRedactError("log line nesting exceeds parser limit") from exc
    except ValueError as exc:  # JSONDecodeError, or an int over the digit limit
        msg = exc.msg if isinstance(exc, json.JSONDecodeError) else "invalid number"
        raise LogRedactError(f"log line is not valid JSON: {msg}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError("log line must be a JSON object")
    report = redact_record(parsed, rules)
    try:
        dumped = json.dumps(
            report.value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise LogRedactError("record cannot be serialised as JSON") from exc
    return RedactionReport(dumped, report.counts)

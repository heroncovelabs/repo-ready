"""Deterministic redaction of secrets and personal data in structured JSON logs.

Variant ``d29a-228``.  The module is stdlib-only and works in three layers:

- :func:`redact_text` applies an ordered sequence of :class:`RedactionRule`
  objects to a single string;
- :func:`redact_record` walks a JSON-compatible mapping, redacts every string
  value, replaces the value of sensitive keys (``password``, ``authorization``,
  ``api_key`` ...) outright, and returns a :class:`RedactionResult`;
- :func:`redact_json_line` parses one JSON log line, redacts it and returns a
  canonical JSON string (sorted keys, compact separators).

The default rules cover bearer tokens, URL-embedded basic-auth credentials,
``api_key``/``access_token`` style assignments, ``password``/``secret`` style
assignments and e-mail addresses.  Every replacement is a fixed marker, so the
same input always produces the same output.

Invalid input raises :class:`LogRedactError` (a :class:`ValueError`) for
malformed content and :class:`TypeError` for wrong argument types.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = [
    "DEFAULT_RULES",
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "RedactionRule",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32
"""Maximum nesting depth accepted by :func:`redact_record`."""

SENSITIVE_KEY_RULE = "sensitive_key"
_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "client_secret",
        "cookie",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "pwd",
        "refresh_token",
        "secret",
        "session",
        "set_cookie",
        "token",
        "x_api_key",
    }
)

JsonValue = Union[None, bool, int, float, str, list, dict]


class LogRedactError(ValueError):
    """Raised when a log record or line is malformed or cannot be redacted."""


@dataclass(frozen=True)
class RedactionRule:
    """A named regular-expression replacement applied to log text.

    ``replacement`` may use back-references (``\\1``) so that a rule can keep
    the key of a ``key=value`` pair and redact only the value.
    """

    name: str
    pattern: "re.Pattern[str]"
    replacement: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise LogRedactError("rule name must be a non-empty string")
        if not isinstance(self.pattern, re.Pattern):
            raise TypeError("rule pattern must be a compiled regular expression")
        if not isinstance(self.replacement, str):
            raise TypeError("rule replacement must be a string")


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of :func:`redact_record`.

    ``hits`` holds ``(rule_name, count)`` pairs sorted by rule name, with only
    non-zero counts.  ``sensitive_key`` counts values replaced because their
    key was sensitive.
    """

    record: dict[str, Any]
    hits: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total(self) -> int:
        """Total number of redactions performed."""
        return sum(count for _, count in self.hits)


_VALUE = r"[A-Za-z0-9._~+/=-]{8,}"

DEFAULT_RULES: tuple[RedactionRule, ...] = (
    RedactionRule(
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
        "Bearer " + REDACTED,
    ),
    RedactionRule(
        "url_credentials",
        re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@"),
        r"\1" + REDACTED + "@",
    ),
    RedactionRule(
        "api_key",
        re.compile(
            r"(?i)(\b(?:api[_-]?key|x-api-key|access[_-]?token)\b[\"']?\s*[:=]\s*[\"']?)" + _VALUE
        ),
        r"\1" + REDACTED,
    ),
    RedactionRule(
        "credential",
        re.compile(r"(?i)(\b(?:password|passwd|pwd|secret)\b[\"']?\s*[:=]\s*[\"']?)[^\s\"',;&]+"),
        r"\1" + REDACTED,
    ),
    RedactionRule(
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        "[REDACTED_EMAIL]",
    ),
)


def _check_rules(rules: Sequence[RedactionRule] | None) -> tuple[RedactionRule, ...]:
    if rules is None:
        return DEFAULT_RULES
    if not isinstance(rules, (list, tuple)):
        raise TypeError("rules must be a list or tuple of RedactionRule, or None")
    for rule in rules:
        if not isinstance(rule, RedactionRule):
            raise TypeError("every rule must be a RedactionRule")
    return tuple(rules)


def _apply_rules(text: str, rules: tuple[RedactionRule, ...]) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for rule in rules:
        text, n = rule.pattern.subn(rule.replacement, text)
        if n:
            counts[rule.name] = counts.get(rule.name, 0) + n
    return text, counts


def redact_text(text: str, rules: Sequence[RedactionRule] | None = None) -> str:
    """Return ``text`` with every rule applied in order.

    ``rules=None`` selects :data:`DEFAULT_RULES`; an empty sequence applies
    no rules and returns the text unchanged.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    checked = _check_rules(rules)
    return _apply_rules(text, checked)[0]


def _check_json_value(value: Any, depth: int, path: str) -> None:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path}")
            _check_json_value(item, depth + 1, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_json_value(item, depth + 1, f"{path}[{index}]")
        return
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path}")


def _redact_value(
    value: Any,
    key: str | None,
    rules: tuple[RedactionRule, ...],
    counts: dict[str, int],
) -> Any:
    if key is not None and key.lower().replace("-", "_") in _SENSITIVE_KEYS and value is not None:
        counts[SENSITIVE_KEY_RULE] = counts.get(SENSITIVE_KEY_RULE, 0) + 1
        return REDACTED
    if isinstance(value, str):
        text, hit = _apply_rules(value, rules)
        for name, n in hit.items():
            counts[name] = counts.get(name, 0) + n
        return text
    if isinstance(value, Mapping):
        return {k: _redact_value(v, k, rules, counts) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, None, rules, counts) for item in value]
    return value


def redact_record(
    record: Mapping[str, Any],
    rules: Sequence[RedactionRule] | None = None,
) -> RedactionResult:
    """Redact a JSON-compatible mapping and report what was changed.

    The input is never mutated.  Keys must be strings, numbers must be finite,
    and only ``None``, ``bool``, ``int``, ``float``, ``str``, lists/tuples and
    string-keyed mappings are accepted.  Nesting is limited to
    :data:`MAX_DEPTH` levels.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    checked = _check_rules(rules)
    _check_json_value(record, 0, "$")
    counts: dict[str, int] = {}
    redacted = _redact_value(dict(record), None, checked, counts)
    hits = tuple(sorted((name, n) for name, n in counts.items() if n))
    return RedactionResult(record=redacted, hits=hits)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-standard JSON constant {name} is not allowed")


def redact_json_line(line: str, rules: Sequence[RedactionRule] | None = None) -> str:
    """Redact one JSON log line and return it as canonical JSON.

    The line must be a JSON object.  Output uses sorted keys and compact
    separators, so identical records always serialize identically.
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    checked = _check_rules(rules)
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError("JSON log line must be an object")
    result = redact_record(parsed, checked)
    try:
        return json.dumps(result.record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError, TypeError) as exc:
        raise LogRedactError(f"cannot serialize redacted record: {exc}") from exc

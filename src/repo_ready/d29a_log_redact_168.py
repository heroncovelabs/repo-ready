"""Deterministic redaction of bearer tokens, API keys and credentials in JSON-style log records.

Variant d29a-168. Stdlib only. Every public function validates its arguments
and raises :class:`LogRedactError` (a ``ValueError``) on malformed input.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Iterable

__all__ = [
    "DEFAULT_RULES",
    "DEFAULT_SENSITIVE_KEYS",
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionRule",
    "RedactionResult",
    "RuleHit",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 32
SENSITIVE_KEY_RULE: Final[str] = "sensitive_key"


class LogRedactError(ValueError):
    """Raised when a log record, text, rule or option has an invalid type or value."""


@dataclass(frozen=True)
class RedactionRule:
    """A named regular-expression substitution applied to string values.

    ``replacement`` may use backreferences such as ``\\1`` to keep context.
    """

    name: str
    pattern: re.Pattern[str]
    replacement: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise LogRedactError("rule name must be a non-empty string")
        if not isinstance(self.pattern, re.Pattern):
            raise LogRedactError(f"rule {self.name!r}: pattern must be a compiled regex")
        if not isinstance(self.replacement, str):
            raise LogRedactError(f"rule {self.name!r}: replacement must be a string")


@dataclass(frozen=True)
class RuleHit:
    """How many substitutions a single rule performed."""

    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of redacting one record: the cleaned record plus per-rule hit counts."""

    record: dict[str, Any]
    hits: tuple[RuleHit, ...]

    @property
    def total(self) -> int:
        """Total number of substitutions across all rules."""
        return sum(hit.count for hit in self.hits)


DEFAULT_RULES: Final[tuple[RedactionRule, ...]] = (
    RedactionRule(
        name="url_credentials",
        pattern=re.compile(r"(?P<scheme>\b[a-zA-Z][a-zA-Z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@"),
        replacement=r"\g<scheme>" + REDACTED + "@",
    ),
    RedactionRule(
        name="bearer_token",
        pattern=re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/\-]+=*"),
        replacement=r"\1" + REDACTED,
    ),
    RedactionRule(
        name="credential_assignment",
        pattern=re.compile(
            r"(?i)(\b(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|client[_-]?secret"
            r"|refresh[_-]?token|private[_-]?key|passwd|password|secret|token)"
            r"[\"']?\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s\"',;&}]+)"
        ),
        replacement=r"\1" + REDACTED,
    ),
    RedactionRule(
        name="email",
        pattern=re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        replacement="[REDACTED_EMAIL]",
    ),
)

DEFAULT_SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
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


def _check_rules(rules: Sequence[RedactionRule] | None) -> tuple[RedactionRule, ...]:
    if rules is None:
        return DEFAULT_RULES
    if not isinstance(rules, (list, tuple)):
        raise LogRedactError("rules must be a list or tuple of RedactionRule, or None")
    for rule in rules:
        if not isinstance(rule, RedactionRule):
            raise LogRedactError("every rule must be a RedactionRule")
    return tuple(rules)


def _check_sensitive_keys(keys: Iterable[str] | None) -> frozenset[str]:
    if keys is None:
        return DEFAULT_SENSITIVE_KEYS
    if not isinstance(keys, (list, tuple, set, frozenset)):
        raise LogRedactError("sensitive_keys must be a list, tuple, set or frozenset of strings, or None")
    normalized: set[str] = set()
    for key in keys:
        if not isinstance(key, str) or not key.strip():
            raise LogRedactError("sensitive keys must be non-empty strings")
        normalized.add(_normalize_key(key))
    return frozenset(normalized)


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a str, got {type(text).__name__}")
    return text


def redact_text(
    text: str, rules: Sequence[RedactionRule] | None = None
) -> tuple[str, tuple[RuleHit, ...]]:
    """Apply ``rules`` (default :data:`DEFAULT_RULES`) in order to ``text``.

    Returns the redacted text and a tuple of :class:`RuleHit` for every rule
    that performed at least one substitution, in rule order.
    """
    value = _check_text(text)
    applied = _check_rules(rules)
    hits: list[RuleHit] = []
    for rule in applied:
        value, count = rule.pattern.subn(rule.replacement, value)
        if count:
            hits.append(RuleHit(rule=rule.name, count=count))
    return value, tuple(hits)


class _Redactor:
    def __init__(self, rules: tuple[RedactionRule, ...], sensitive_keys: frozenset[str]) -> None:
        self.rules = rules
        self.sensitive_keys = sensitive_keys
        self.counts: dict[str, int] = {}

    def _bump(self, rule: str, count: int = 1) -> None:
        self.counts[rule] = self.counts.get(rule, 0) + count

    def value(self, value: object, path: str, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH} at {path}")
        if value is None or isinstance(value, bool) or isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite float at {path}")
            return value
        if isinstance(value, str):
            cleaned, hits = redact_text(value, self.rules)
            for hit in hits:
                self._bump(hit.rule, hit.count)
            return cleaned
        if isinstance(value, Mapping):
            return self.mapping(value, path, depth + 1)
        if isinstance(value, (list, tuple)):
            return [self.value(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(value)]
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")

    def mapping(self, record: Mapping[Any, Any], path: str, depth: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in record:
            if not isinstance(key, str):
                raise LogRedactError(f"record keys must be str, got {type(key).__name__} at {path}")
        for key in sorted(record):
            child_path = f"{path}.{key}" if path else key
            raw = record[key]
            if _normalize_key(key) in self.sensitive_keys and raw is not None:
                out[key] = REDACTED
                self._bump(SENSITIVE_KEY_RULE)
                continue
            out[key] = self.value(raw, child_path, depth)
        return out


def redact_record(
    record: Mapping[str, Any],
    rules: Sequence[RedactionRule] | None = None,
    sensitive_keys: Iterable[str] | None = None,
) -> RedactionResult:
    """Redact one structured log record.

    * Values under keys in ``sensitive_keys`` (default :data:`DEFAULT_SENSITIVE_KEYS`,
      matched case-insensitively with ``-`` treated as ``_``) are replaced by
      :data:`REDACTED` whenever they are not ``None``.
    * Every other string value, including strings nested in dicts and lists,
      is passed through ``rules``.
    * Output keys are sorted, so the result does not depend on insertion order.

    Raises :class:`LogRedactError` for a non-mapping record, non-string keys,
    unsupported value types, non-finite floats or nesting deeper than
    :data:`MAX_DEPTH`.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    applied = _check_rules(rules)
    keys = _check_sensitive_keys(sensitive_keys)
    redactor = _Redactor(applied, keys)
    cleaned = redactor.mapping(record, "", 0)
    order = [rule.name for rule in applied] + [SENSITIVE_KEY_RULE]
    hits = tuple(RuleHit(rule=name, count=redactor.counts[name]) for name in order if redactor.counts.get(name))
    return RedactionResult(record=cleaned, hits=hits)


def redact_records(
    records: Sequence[Mapping[str, Any]],
    rules: Sequence[RedactionRule] | None = None,
    sensitive_keys: Iterable[str] | None = None,
) -> tuple[RedactionResult, ...]:
    """Redact a sequence of records, returning results in the same order."""
    if not isinstance(records, (list, tuple)):
        raise LogRedactError(f"records must be a list or tuple, got {type(records).__name__}")
    applied = _check_rules(rules)
    keys = _check_sensitive_keys(sensitive_keys)
    return tuple(redact_record(record, applied, keys) for record in records)

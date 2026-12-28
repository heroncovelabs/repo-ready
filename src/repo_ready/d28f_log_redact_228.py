"""Redact secrets from structured JSON log records (variant d28f-228).

``redact_record(record)`` walks a JSON-compatible log record (a ``dict`` with
string keys whose values are ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` or ``dict``) and returns a redacted deep copy together with
a report of every redaction:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``clientSecret``, ...) are replaced wholesale by the mask;
- inside every other string, credentials embedded in URLs, bearer tokens,
  ``key=value`` secret assignments, AWS access key ids and email addresses are
  replaced by the mask.

Output dicts are rebuilt with sorted keys and redactions are reported in that
same traversal order, so identical input always yields identical output.
Malformed records raise ``LogRedactError``. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_MASK",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

DEFAULT_MASK = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Compacted (lower-cased, alphanumeric-only) key names whose values are always masked.
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorization",
        "clientsecret",
        "cookie",
        "passwd",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "setcookie",
        "token",
    }
)

SENSITIVE_KEY_RULE = "sensitive-key"

# (rule, pattern, replacement template) applied in order; ``{mask}`` is filled in per call.
# URL credentials go first so their ``user:pass@host`` part is not half-matched as an email.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url-credentials",
        re.compile(r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE),
        r"\g<scheme>{mask}@",
    ),
    ("bearer-token", re.compile(r"\b(?P<scheme>Bearer)\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\g<scheme> {mask}"),
    (
        "key-value-secret",
        re.compile(
            r"(?P<key>\b(?:api[_-]?key|access[_-]?token|token|secret|passw(?:or)?d)\s*[:=]\s*)[^\s,;&\"'\[\]]+",
            re.IGNORECASE,
        ),
        r"\g<key>{mask}",
    ),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "{mask}"),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), "{mask}"),
)


class LogRedactError(ValueError):
    """Raised when a log record or redaction setting is malformed."""


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings; ``sensitive_keys`` are compacted on construction."""

    mask: str = DEFAULT_MASK
    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.mask, str) or not self.mask.strip():
            raise LogRedactError("mask must be a non-blank string")
        if not isinstance(self.max_depth, int) or isinstance(self.max_depth, bool) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")
        if isinstance(self.sensitive_keys, str) or not isinstance(self.sensitive_keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        compacted = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _compact(key):
                raise LogRedactError(f"sensitive key must be a string with letters or digits: {key!r}")
            compacted.add(_compact(key))
        object.__setattr__(self, "sensitive_keys", frozenset(compacted))


@dataclass(frozen=True)
class Redaction:
    """One rule firing at a JSON pointer (RFC 6901) ``path``; ``count`` is the number of matches."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus the redactions applied, in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _pointer(parent: str, token: str | int) -> str:
    return f"{parent}/{str(token).replace('~', '~0').replace('/', '~1')}"


def redact_text(text: str, mask: str = DEFAULT_MASK) -> tuple[str, tuple[tuple[str, int], ...]]:
    """Mask secrets inside ``text``; return the new text and ``(rule, count)`` for each rule that fired."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(mask, str) or not mask.strip():
        raise LogRedactError("mask must be a non-blank string")
    hits = []
    for rule, pattern, template in _TEXT_RULES:
        replacement = template.format(mask=mask.replace("\\", "\\\\"))
        text, count = pattern.subn(replacement, text)
        if count:
            hits.append((rule, count))
    return text, tuple(hits)


def _redact_value(value: Any, path: str, depth: int, config: RedactionConfig, out: list[Redaction]) -> Any:
    if depth > config.max_depth:
        raise LogRedactError(f"record nested deeper than {config.max_depth} at {path or '/'}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return value
    if isinstance(value, str):
        text, hits = redact_text(value, config.mask)
        out.extend(Redaction(path, rule, count) for rule, count in hits)
        return text
    if isinstance(value, list):
        return [_redact_value(item, _pointer(path, i), depth + 1, config, out) for i, item in enumerate(value)]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
        redacted = {}
        for key in sorted(value):
            child = _pointer(path, key)
            if value[key] is not None and _compact(key) in config.sensitive_keys:
                redacted[key] = config.mask
                out.append(Redaction(child, SENSITIVE_KEY_RULE, 1))
            else:
                redacted[key] = _redact_value(value[key], child, depth + 1, config, out)
        return redacted
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def redact_record(record: dict[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record``; the input is never mutated."""
    if not isinstance(record, dict):
        raise LogRedactError(f"record must be a dict, got {type(record).__name__}")
    if config is None:
        config = RedactionConfig()
    elif not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    redactions: list[Redaction] = []
    redacted = _redact_value(record, "", 1, config, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_records(records: Iterable[dict[str, Any]], config: RedactionConfig | None = None) -> list[RedactionResult]:
    """Redact each record in input order; an empty iterable yields an empty list."""
    if isinstance(records, (str, bytes, dict)) or not isinstance(records, Iterable):
        raise LogRedactError("records must be an iterable of dicts")
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, config))
        except LogRedactError as exc:
            raise LogRedactError(f"record {index}: {exc}") from exc
    return results


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Parse one JSON-lines log record, redact it and re-serialise it compactly with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")

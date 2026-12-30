"""Redact bearer tokens, API keys and email/credential patterns from log records.

Public API (standard library only, fully deterministic):

- ``redact_text(text)`` redacts one string and returns a ``RedactionResult``
  whose ``value`` is the redacted ``str``.
- ``redact_record(record)`` redacts a structured (JSON-like) mapping. Keys are
  emitted in sorted order; values under secret-named keys are replaced
  wholesale; nested mappings and sequences are walked recursively.
- ``redact_json_line(line)`` parses one JSON log line, redacts the record and
  returns it re-serialised canonically (sorted keys, compact separators).

Every public function validates its arguments before touching them and raises
``TypeError`` for wrong types and ``LogRedactError`` (a ``ValueError``) for
malformed content such as non-finite floats, excessive nesting, key collisions
or invalid JSON. ``RedactionResult.counts`` reports how many times each rule
fired, sorted by rule name, so callers can audit redaction without seeing the
raw secrets.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

_REDACTED_TOKEN = re.escape(REDACTED)


class LogRedactError(ValueError):
    """Raised when log content is malformed and cannot be redacted safely."""


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of a redaction: the redacted ``value`` and per-rule hit ``counts``.

    ``counts`` is a tuple of ``(rule_name, hits)`` pairs sorted by rule name;
    rules that did not fire are omitted.
    """

    value: Any
    counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        """Total number of redactions performed."""
        return sum(hits for _, hits in self.counts)


# Text rules, applied in this order. Each entry is (rule, pattern, replacement).
# Replacements are strings or callables; ``\g<name>`` keeps the non-secret parts.
_URL_CREDENTIALS = re.compile(
    r"(?P<prefix>\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:)(?!" + _REDACTED_TOKEN + r"@)[^\s/@]+@"
)
_BEARER = re.compile(r"(?P<prefix>\bBearer\s+)(?!" + _REDACTED_TOKEN + r")[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SECRET_ASSIGNMENT = re.compile(
    r"(?P<prefix>(?:api[_-]?key|x-api-key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret"
    r"|password|passwd|token)[\"']?\s*[:=]\s*[\"']?)(?!" + _REDACTED_TOKEN + r")[^\s\"',;&]+",
    re.IGNORECASE,
)
_API_KEY_SHAPES = re.compile(
    r"\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bxox[abposr]-[A-Za-z0-9-]{10,}\b"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("url-credentials", _URL_CREDENTIALS, r"\g<prefix>" + REDACTED + "@"),
    ("bearer-token", _BEARER, r"\g<prefix>" + REDACTED),
    ("secret-assignment", _SECRET_ASSIGNMENT, r"\g<prefix>" + REDACTED),
    ("api-key-shape", _API_KEY_SHAPES, REDACTED),
    ("email", _EMAIL, REDACTED),
)

# Compacted (lower-cased, alphanumeric-only) key names whose values are always secret.
_SECRET_KEY_SUFFIXES = ("apikey", "accesskey", "authtoken", "accesstoken", "clientsecret", "passwd", "password", "secret", "token")
_SENSITIVE_KEY_RULE = "sensitive-key"

_JSON_SCALARS = (str, int, float, bool, type(None))


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(compact.endswith(suffix) for suffix in _SECRET_KEY_SUFFIXES)


def _apply_text_rules(text: str, counter: Counter[str]) -> str:
    for rule, pattern, replacement in _TEXT_RULES:
        text, hits = pattern.subn(replacement, text)
        if hits:
            counter[rule] += hits
    return text


def _walk(value: object, depth: int, counter: Counter[str]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    if isinstance(value, str):
        return _apply_text_rules(value, counter)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite float values cannot be serialised")
        return value
    if isinstance(value, Mapping):
        return _walk_mapping(value, depth, counter)
    if isinstance(value, (list, tuple)):
        return [_walk(item, depth + 1, counter) for item in value]
    raise TypeError(f"unsupported value type in log record: {type(value).__name__}")


def _walk_mapping(record: Mapping[Any, Any], depth: int, counter: Counter[str]) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}")
    entries: list[tuple[str, str]] = []
    for key in record:
        entries.append((_apply_text_rules(key, counter), key))
    entries.sort()
    out: dict[str, Any] = {}
    for new_key, key in entries:
        if new_key in out:
            raise LogRedactError(f"keys collide after redaction: {new_key!r}")
        item = record[key]
        if _is_secret_key(key) and isinstance(item, (str, int, float)) and not isinstance(item, bool):
            counter[_SENSITIVE_KEY_RULE] += 1
            out[new_key] = REDACTED
        else:
            out[new_key] = _walk(item, depth + 1, counter)
    return out


def _result(value: Any, counter: Counter[str]) -> RedactionResult:
    return RedactionResult(value=value, counts=tuple(sorted(counter.items())))


def redact_text(text: str) -> RedactionResult:
    """Redact bearer tokens, credential URLs, secret assignments, API key shapes and emails."""
    _check_text(text, "text")
    counter: Counter[str] = Counter()
    return _result(_apply_text_rules(text, counter), counter)


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a structured log record; ``value`` is a new dict with keys in sorted order.

    Values under secret-named keys (``password``, ``api_key``, ``token``, ...)
    are replaced with ``REDACTED`` when they are strings or numbers.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    counter: Counter[str] = Counter()
    return _result(_walk_mapping(record, 0, counter), counter)


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite JSON constant is not allowed: {name}")


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON log line, redact it, and return canonical JSON text as ``value``."""
    _check_text(line, "line")
    if not line.strip():
        raise LogRedactError("log line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON log line must be an object, not {type(parsed).__name__}")
    counter: Counter[str] = Counter()
    try:
        redacted = _walk_mapping(parsed, 0, counter)
        text = json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except ValueError as exc:
        if isinstance(exc, LogRedactError):
            raise
        raise LogRedactError(f"record cannot be serialised: {exc}") from exc
    return _result(text, counter)

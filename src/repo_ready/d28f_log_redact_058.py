"""Deterministic redaction of secrets and personal identifiers in JSON logs.

Variant d28f-058.  The module is stdlib-only and has three layers:

- ``redact_text`` rewrites one string.  It masks bearer tokens, credential
  assignments (``password=...``, ``api_key: ...``, ``"token": "..."``),
  well-known prefixed tokens (``sk-``, ``ghp_``, ``xoxb-``, ``AKIA``) and
  email addresses.
- ``redact_record`` walks a structured log record (nested dicts and lists of
  JSON-compatible values).  Values stored under sensitive key names are
  replaced wholesale; every other string is passed through ``redact_text``.
- ``redact_json_line`` parses one JSON log line, redacts it and serialises it
  with sorted keys so the same input always yields the same output.

Redaction is idempotent: redacting an already redacted value changes nothing
and reports no further matches.  Wrong argument types raise ``TypeError``;
wrong values (malformed JSON, non-finite numbers, non-string keys, nesting
deeper than ``MAX_DEPTH``) raise ``LogRedactError``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

__all__ = [
    "CATEGORIES",
    "MAX_DEPTH",
    "PLACEHOLDER",
    "LogRedactError",
    "RedactedRecord",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

PLACEHOLDER: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 32

CATEGORIES: Final[tuple[str, ...]] = (
    "bearer_token",
    "credential",
    "email",
    "prefixed_token",
    "sensitive_key",
)

SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "access_key",
        "api_key",
        "apikey",
        "authorization",
        "client_secret",
        "cookie",
        "passwd",
        "password",
        "private_key",
        "pwd",
        "secret",
        "set_cookie",
        "token",
    }
)

_BEARER_RE: Final = re.compile(r"(?i)\b(Bearer)([ \t]+)(?!\[REDACTED\])[A-Za-z0-9._~+/-]+=*")
_CREDENTIAL_RE: Final = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|client[_-]?secret)"
    r"(([\"']?)[ \t]*[:=][ \t]*)"
    r"(\"[^\"]*\"|'[^']*'|(?!\[REDACTED\])[^\s,;&\"']+)"
)
_PREFIXED_TOKEN_RE: Final = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{16,}|xoxb-[A-Za-z0-9-]{8,}|AKIA[0-9A-Z]{16})\b"
)
_EMAIL_RE: Final = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)


class LogRedactError(ValueError):
    """Raised when a log value is malformed or outside the supported shape."""


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of ``redact_text``: the rewritten text and per-category match counts."""

    text: str
    counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return sum(count for _, count in self.counts)


@dataclass(frozen=True)
class RedactedRecord:
    """Outcome of ``redact_record``: the redacted record and per-category counts."""

    data: dict[str, object]
    counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return sum(count for _, count in self.counts)


def _counts_tuple(counts: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple((name, counts[name]) for name in CATEGORIES if counts.get(name, 0))


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _substitute(
    pattern: re.Pattern[str],
    repl: Callable[[re.Match[str]], str] | str,
    text: str,
    counts: dict[str, int],
    category: str,
) -> str:
    def wrapped(match: re.Match[str]) -> str:
        counts[category] = counts.get(category, 0) + 1
        return repl(match) if callable(repl) else repl

    return pattern.sub(wrapped, text)


def _redact_text_into(text: str, counts: dict[str, int]) -> str:
    text = _substitute(
        _BEARER_RE,
        lambda m: f"{m.group(1)}{m.group(2)}{PLACEHOLDER}",
        text,
        counts,
        "bearer_token",
    )
    text = _substitute(
        _CREDENTIAL_RE,
        lambda m: f"{m.group(1)}{m.group(2)}{PLACEHOLDER}",
        text,
        counts,
        "credential",
    )
    text = _substitute(_PREFIXED_TOKEN_RE, PLACEHOLDER, text, counts, "prefixed_token")
    text = _substitute(_EMAIL_RE, PLACEHOLDER, text, counts, "email")
    return text


def redact_text(text: str) -> RedactionResult:
    """Redact secrets and email addresses from one string.

    Raises ``TypeError`` if ``text`` is not a ``str``.
    """
    _check_str(text, "text")
    counts: dict[str, int] = {}
    redacted = _redact_text_into(text, counts)
    return RedactionResult(redacted, _counts_tuple(counts))


def _normalise_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _redact_value(value: object, depth: int, counts: dict[str, int]) -> object:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH}")
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record contains a non-finite float")
        return value
    if isinstance(value, str):
        return _redact_text_into(value, counts)
    if isinstance(value, list | tuple):
        return [_redact_value(item, depth + 1, counts) for item in value]
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1, counts)
    raise TypeError(f"unsupported record value type: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], depth: int, counts: dict[str, int]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
        if _normalise_key(key) in SENSITIVE_KEYS:
            if value is not None:
                counts["sensitive_key"] = counts.get("sensitive_key", 0) + 1
            out[key] = PLACEHOLDER if value is not None else None
        else:
            out[key] = _redact_value(value, depth, counts)
    return out


def redact_record(record: Mapping[str, object]) -> RedactedRecord:
    """Return a redacted deep copy of a structured log record.

    Values under sensitive key names (``password``, ``token``, ``authorization``,
    ...) are replaced with ``PLACEHOLDER``; ``None`` stays ``None``.  Other
    strings are redacted with the text rules.  The input is never modified.

    Raises ``TypeError`` for a non-mapping record or an unsupported value type,
    and ``LogRedactError`` for non-str keys, non-finite floats or excessive depth.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counts: dict[str, int] = {}
    data = _redact_mapping(record, 1, counts)
    return RedactedRecord(data, _counts_tuple(counts))


def redact_json_line(line: str) -> str:
    """Redact one JSON log line and return it as a canonical JSON object string.

    The output has sorted keys and no insignificant whitespace.  Raises
    ``TypeError`` for a non-str argument and ``LogRedactError`` when the line
    is not valid JSON, not a JSON object, or otherwise unsupported.
    """
    _check_str(line, "line")
    try:
        parsed = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"line is not valid JSON: {type(exc).__name__}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError("line must be a JSON object")
    redacted = redact_record(parsed).data
    try:
        return json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"record cannot be serialised: {type(exc).__name__}") from None

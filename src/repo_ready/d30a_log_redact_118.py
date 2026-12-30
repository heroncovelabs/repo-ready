"""Deterministically redact credentials from structured JSON log records.

Variant d30a-118. Public API:

- ``redact_text(text)`` redacts one string and returns ``TextRedaction``;
- ``redact_record(record)`` walks a JSON-like mapping and returns a
  ``RedactionResult`` holding a redacted copy plus sorted ``RedactionHit``
  entries (one per path and rule);
- ``redact_log_line(line)`` parses one JSON object log line and returns the
  redacted line serialised with sorted keys and compact separators.

Rules, applied in this fixed order to every string value:

``url_credentials``
    ``scheme://user:password@host`` keeps the scheme and host, hides the
    user information.
``bearer_token``
    the token after ``Bearer``.
``token_shape``
    well-known credential shapes: AWS access key ids, GitHub tokens, Slack
    tokens and secret keys, each recognised by its documented prefix and length.
``key_value_secret``
    the value of ``api_key``, ``password``, ``token``, ... assignments written
    as ``key=value`` or ``"key": "value"``.
``email``
    email addresses, replaced by ``[REDACTED_EMAIL]``.

Keys whose compacted name contains a secret fragment (``password``, ``token``,
``apikey``, ...) have their scalar values replaced wholesale.

Invalid input raises ``TypeError`` (wrong argument type) or ``LogRedactError``
(unsupported value, key, nesting, or malformed JSON). Only the standard library
is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "LogRedactError",
    "RedactionHit",
    "RedactionResult",
    "TextRedaction",
    "redact_log_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32

_RULE_ORDER = ("url_credentials", "bearer_token", "token_shape", "key_value_secret", "email")
_SECRET_KEY_RULE = "secret_key_name"
_RULE_NAMES = frozenset(_RULE_ORDER + (_SECRET_KEY_RULE,))

# Fragments of a compacted (lower-cased, alphanumeric-only) key name marking it as secret.
_SECRET_KEY_FRAGMENTS = ("apikey", "accesskey", "passwd", "password", "privatekey", "secret", "token")

_URL_CREDENTIALS = re.compile(r"\b([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_BEARER = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/-]{6,}=*", re.IGNORECASE)
_TOKEN_SHAPE = re.compile(
    r"(?<![A-Za-z0-9])(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|xox[abposr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,})"
)
_KEY_VALUE = re.compile(
    r"""(["']?\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret|password|passwd|token)\b["']?\s*[:=]\s*["']?)"""
    r"""([^\s"',;&]+)""",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or line cannot be redacted safely."""


@dataclass(frozen=True)
class RedactionHit:
    """Number of replacements one rule made at one record path."""

    path: str
    rule: str
    count: int

    def __post_init__(self) -> None:
        if type(self.path) is not str or not self.path:
            raise LogRedactError("hit path must be a non-empty str")
        if type(self.rule) is not str or self.rule not in _RULE_NAMES:
            raise LogRedactError(f"unknown rule {self.rule!r}")
        if type(self.count) is not int or self.count < 1:
            raise LogRedactError("hit count must be a positive int")


@dataclass(frozen=True)
class TextRedaction:
    """Result of redacting one string."""

    text: str
    counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus the hits that produced it."""

    record: dict[str, Any]
    hits: tuple[RedactionHit, ...]

    def __post_init__(self) -> None:
        if type(self.record) is not dict:
            raise LogRedactError("record must be a dict")
        if type(self.hits) is not tuple or not all(type(h) is RedactionHit for h in self.hits):
            raise LogRedactError("hits must be a tuple of RedactionHit")


def redact_text(text: str) -> TextRedaction:
    """Redact credentials and emails from one string.

    Returns the redacted text and the per-rule replacement counts, in the
    fixed rule order; rules that matched nothing are omitted.
    """
    if type(text) is not str:
        raise TypeError("text must be a str")
    counts: Counter[str] = Counter()
    value = text

    value, n = _URL_CREDENTIALS.subn(r"\1" + REDACTED + "@", value)
    counts["url_credentials"] += n
    value, n = _BEARER.subn(r"\1 " + REDACTED, value)
    counts["bearer_token"] += n
    value, n = _TOKEN_SHAPE.subn(REDACTED, value)
    counts["token_shape"] += n
    value, n = _KEY_VALUE.subn(lambda m: m.group(1) + REDACTED, value)
    counts["key_value_secret"] += n
    value, n = _EMAIL.subn(REDACTED_EMAIL, value)
    counts["email"] += n

    return TextRedaction(value, tuple((rule, counts[rule]) for rule in _RULE_ORDER if counts[rule]))


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted copy of a JSON-like record.

    Supported values: ``str``, ``bool``, ``int``, finite ``float``, ``None``,
    ``dict`` with ``str`` keys, and ``list``/``tuple``. Output keys are sorted;
    hits are sorted by ``(path, rule)``. The input is not modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a Mapping")
    hits: list[RedactionHit] = []
    redacted = _redact_value(record, "$", 0, hits)
    hits.sort(key=lambda h: (h.path, h.rule))
    return RedactionResult(redacted, tuple(hits))


def redact_log_line(line: str) -> str:
    """Redact one JSON object log line and return it as canonical JSON text."""
    if type(line) is not str:
        raise TypeError("line must be a str")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError("log line must hold a JSON object")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite JSON constant {name} is not allowed")


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isascii() and ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: Any, path: str, depth: int, hits: list[RedactionHit]) -> Any:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"nesting deeper than {MAX_DEPTH} at {path}")
    if value is None or type(value) is bool or type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path}")
        return value
    if type(value) is str:
        result = redact_text(value)
        for rule, count in result.counts:
            hits.append(RedactionHit(path, rule, count))
        return result.text
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in sorted(value, key=_key_sort):
            if type(key) is not str:
                raise LogRedactError(f"non-string key {key!r} at {path}")
            child_path = f"{path}.{key}"
            child = value[key]
            if _is_secret_key(key) and child is not None and not isinstance(child, (Mapping, list, tuple)):
                _check_scalar(child, child_path)
                hits.append(RedactionHit(child_path, _SECRET_KEY_RULE, 1))
                out[key] = REDACTED
            else:
                out[key] = _redact_value(child, child_path, depth + 1, hits)
        return out
    if type(value) in (list, tuple):
        return [_redact_value(item, f"{path}[{index}]", depth + 1, hits) for index, item in enumerate(value)]
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _check_scalar(value: Any, path: str) -> None:
    if type(value) is float and not math.isfinite(value):
        raise LogRedactError(f"non-finite float at {path}")
    if type(value) not in (str, bool, int, float):
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _key_sort(key: Any) -> tuple[int, str]:
    # Non-str keys are rejected later; the sort key only has to be total.
    return (0, key) if type(key) is str else (1, repr(key))

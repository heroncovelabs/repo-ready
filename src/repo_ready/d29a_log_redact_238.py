"""Deterministic redaction of credentials and personal identifiers in JSON log records.

Variant d29a-238. Stdlib only, no I/O.

Public API:

- :func:`redact_text` redacts secrets inside a single string and reports the
  rule names that fired.
- :func:`redact_record` walks a JSON-compatible mapping, redacting every string
  value and every value stored under a sensitive key (``password``, ``token``,
  ``authorization``, ...). It returns a fresh :class:`RedactedRecord`.
- :func:`redact_json_line` parses one JSON object line and redacts it.

Redaction is pure and repeatable: the same input always produces the same
output, hits are sorted by ``(path, rule)``, and :meth:`RedactedRecord.to_json`
serialises with sorted keys and no insignificant whitespace.

Replacements have the form ``[REDACTED:<rule>]`` so a reader can tell what was
removed. Argument errors are reported as :class:`TypeError` (wrong type) or
:class:`LogRedactError` (a ``ValueError`` for malformed or out-of-range data).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BASIC_AUTH",
    "BEARER_TOKEN",
    "CREDENTIAL_ASSIGNMENT",
    "EMAIL",
    "MAX_DEPTH",
    "MAX_INT_BITS",
    "API_KEY",
    "SENSITIVE_KEY",
    "URL_CREDENTIAL",
    "LogRedactError",
    "RedactedRecord",
    "RedactedText",
    "RedactionHit",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

BEARER_TOKEN = "bearer_token"
BASIC_AUTH = "basic_auth"
API_KEY = "api_key"
CREDENTIAL_ASSIGNMENT = "credential_assignment"
URL_CREDENTIAL = "url_credential"
EMAIL = "email"
SENSITIVE_KEY = "sensitive_key"

MAX_DEPTH = 64
MAX_INT_BITS = 4096

SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "credential",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "token",
    }
)

JsonValue = Any  # str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]


class LogRedactError(ValueError):
    """Raised for malformed, non-finite, too deep, cyclic or out-of-range input."""


@dataclass(frozen=True)
class RedactionHit:
    """One redaction: where it happened (``$``-rooted path) and which rule fired."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactedText:
    """Result of :func:`redact_text`: the redacted text and the sorted unique rule names."""

    text: str
    rules: tuple[str, ...]


@dataclass(frozen=True)
class RedactedRecord:
    """Result of :func:`redact_record`: a redacted copy and the sorted hits."""

    record: dict[str, JsonValue]
    hits: tuple[RedactionHit, ...]

    def to_json(self) -> str:
        """Serialise the record deterministically (sorted keys, compact, ASCII-safe)."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _label(rule: str) -> str:
    return f"[REDACTED:{rule}]"


_TEXT_RULES: tuple[tuple[str, re.Pattern[str], Any], ...] = (
    (
        URL_CREDENTIAL,
        re.compile(r"(?P<scheme>\b[A-Za-z][A-Za-z0-9+.\-]*://)(?P<user>[^\s/:@]+):(?P<pw>[^\s/@]+)@"),
        lambda m: f"{m.group('scheme')}{m.group('user')}:{_label(URL_CREDENTIAL)}@",
    ),
    (
        BEARER_TOKEN,
        re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
        lambda m: f"Bearer {_label(BEARER_TOKEN)}",
    ),
    (
        BASIC_AUTH,
        re.compile(r"\bBasic\s+[A-Za-z0-9+/]{8,}=*", re.IGNORECASE),
        lambda m: f"Basic {_label(BASIC_AUTH)}",
    ),
    (
        API_KEY,
        re.compile(
            r"(?<![A-Za-z0-9_\-])(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|github_pat_[A-Za-z0-9_]{22,}|sk-[A-Za-z0-9_\-]{16,}"
            r"|xox[abprs]-[A-Za-z0-9\-]{10,})(?![A-Za-z0-9_\-])"
        ),
        lambda m: _label(API_KEY),
    ),
    (
        CREDENTIAL_ASSIGNMENT,
        re.compile(
            r"(?i)\b(?P<key>api[_\-]?key|access[_\-]?token|auth[_\-]?token|client[_\-]?secret"
            r"|passwd|password|secret|token)(?P<q1>[\"']?)(?P<sep>\s*[=:]\s*)"
            r"(?P<q2>[\"']?)(?P<val>[^\s\"',;&]+)"
        ),
        lambda m: (
            m.group(0)
            if m.group("val").startswith("[REDACTED:")
            else (
                f"{m.group('key')}{m.group('q1')}{m.group('sep')}"
                f"{m.group('q2')}{_label(CREDENTIAL_ASSIGNMENT)}"
            )
        ),
    ),
    (
        EMAIL,
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"),
        lambda m: _label(EMAIL),
    ),
)


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def redact_text(text: str) -> RedactedText:
    """Redact credentials and emails inside ``text``.

    Raises :class:`TypeError` if ``text`` is not a ``str`` (bytes are rejected).
    """
    _check_str(text, "text")
    rules: set[str] = set()
    out = text
    for rule, pattern, replace in _TEXT_RULES:
        out, count = _sub_counting(pattern, replace, out)
        if count:
            rules.add(rule)
    return RedactedText(out, tuple(sorted(rules)))


def _sub_counting(pattern: re.Pattern[str], replace: Any, text: str) -> tuple[str, int]:
    count = 0

    def _wrapped(m: re.Match[str]) -> str:
        nonlocal count
        replacement = replace(m)
        if replacement != m.group(0):
            count += 1
        return replacement

    return pattern.sub(_wrapped, text), count


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Return a redacted deep copy of a JSON-compatible ``record``.

    ``record`` must be a mapping with string keys. Values may be ``str``, ``int``
    (bounded by :data:`MAX_INT_BITS`), finite ``float``, ``bool``, ``None``,
    lists, or mappings with string keys, nested at most :data:`MAX_DEPTH` deep.
    Any other type raises :class:`TypeError`; NaN, infinities, cycles, excessive
    depth and oversized integers raise :class:`LogRedactError`.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    hits: set[RedactionHit] = set()
    copied = _redact_value(record, "$", 0, hits, ancestors=set())
    return RedactedRecord(copied, tuple(sorted(hits, key=lambda h: (h.path, h.rule))))


def _redact_value(
    value: Any, path: str, depth: int, hits: set[RedactionHit], ancestors: set[int]
) -> JsonValue:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        result = redact_text(value)
        for rule in result.rules:
            hits.add(RedactionHit(path, rule))
        return result.text
    if isinstance(value, int):
        if value.bit_length() > MAX_INT_BITS:
            raise LogRedactError(f"integer at {path} exceeds {MAX_INT_BITS} bits")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path}")
        return value
    if isinstance(value, (Mapping, list)):
        if id(value) in ancestors:
            raise LogRedactError(f"cycle detected at {path}")
        ancestors.add(id(value))
        try:
            if isinstance(value, Mapping):
                return _redact_mapping(value, path, depth, hits, ancestors)
            return [
                _redact_value(item, f"{path}[{index}]", depth + 1, hits, ancestors)
                for index, item in enumerate(value)
            ]
        finally:
            ancestors.discard(id(value))
    raise TypeError(f"unsupported value type at {path}: {type(value).__name__}")


def _redact_mapping(
    mapping: Mapping[Any, Any],
    path: str,
    depth: int,
    hits: set[RedactionHit],
    ancestors: set[int],
) -> dict[str, JsonValue]:
    for key in mapping:
        if not isinstance(key, str):
            raise TypeError(f"mapping key at {path} must be str, got {type(key).__name__}")
    out: dict[str, JsonValue] = {}
    for key in sorted(mapping):
        child_path = f"{path}.{key}"
        raw = mapping[key]
        if _is_sensitive_key(key) and raw is not None:
            out[key] = _label(SENSITIVE_KEY)
            hits.add(RedactionHit(child_path, SENSITIVE_KEY))
            continue
        out[key] = _redact_value(raw, child_path, depth + 1, hits, ancestors)
    return out


def _is_sensitive_key(key: str) -> bool:
    return key.strip().lower().replace("-", "_") in SENSITIVE_KEYS


def redact_json_line(line: str) -> RedactedRecord:
    """Parse one JSON object ``line`` and return its redacted record.

    Raises :class:`TypeError` if ``line`` is not a ``str``, and
    :class:`LogRedactError` if it is not valid JSON, not a JSON object, or
    contains ``NaN``/``Infinity`` literals.
    """
    _check_str(line, "line")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON line must be an object, got {type(parsed).__name__}")
    return redact_record(parsed)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite JSON constant: {name}")

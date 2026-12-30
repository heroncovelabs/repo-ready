"""Redact secrets from structured JSON log records (variant d30a-088).

``redact_record(record)`` takes a JSON-like mapping (dict with string keys;
values are str, int, float, bool, None, list or dict) and returns a
``RedactionResult`` holding a redacted copy plus the list of redactions made.
The input is never mutated.

Redacted material:

- bearer tokens (``Bearer <token>``);
- well-known API key shapes (``sk-`` style keys, AWS access key ids, GitHub
  and Slack tokens);
- credentials embedded in URLs (``scheme://user:password@host``);
- ``key=value`` / ``key: value`` assignments whose key names a secret
  (``api_key``, ``password``, ``token``, ...);
- email addresses;
- the values of record fields whose key names a secret, whatever the value.

``redact_json_line(line)`` applies the same redaction to one JSON object
serialized as text and returns the redacted JSON text.

Output is deterministic: object keys are visited in sorted order, redactions
are reported in visiting order, and serialized JSON has sorted keys. Only the
Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "EMAIL_REDACTED",
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
EMAIL_REDACTED = "[REDACTED_EMAIL]"
MAX_DEPTH = 32

_SCALAR_TYPES = (str, int, float, bool)

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a field as secret.
_SECRET_KEY_FRAGMENTS = ("accesskey", "apikey", "authtoken", "passwd", "password", "privatekey", "secret", "token")

# Rules are applied in this order; each (rule, pattern, replacement) acts on the
# current text, so a value already redacted by an earlier rule is not matched again.
_BEARER = re.compile(r"(?i)(\bbearer\s+)(?!\[REDACTED)[A-Za-z0-9._~+/-]+=*")
_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^\s/:@]+):(?!\[REDACTED)([^\s/@]+)@")
_KEY_SHAPES = re.compile(
    r"\bsk-[A-Za-z0-9_-]{16,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bxox[abposr]-[A-Za-z0-9-]{10,}"
)
_ASSIGNMENT = re.compile(
    r"(?i)(?<![A-Za-z0-9_])"
    r"((?:api[_-]?key|access[_-]?token|auth[_-]?token|passwd|password|secret|token)"
    r"[\"']?\s*[:=]\s*[\"']?)"
    r"(?!\[REDACTED)[^\s\"',;&]+"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or JSON line is malformed."""


@dataclass(frozen=True)
class Redaction:
    """One redaction: the JSON pointer of the affected value and the rule that fired."""

    pointer: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """Redacted copy of a record together with the redactions made, in visiting order."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)

    @property
    def count(self) -> int:
        return len(self.redactions)


def _check_text(text: object, name: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be str, not {type(text).__name__}")
    return text


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, key shapes, credentials and emails redacted."""
    return _redact_string(_check_text(text, "text"))[0]


def _redact_string(text: str) -> tuple[str, list[str]]:
    fired: list[str] = []

    def sub(rule: str, pattern: re.Pattern[str], repl: object) -> None:
        nonlocal text
        new, n = pattern.subn(repl, text)  # type: ignore[arg-type]
        if n:
            text = new
            fired.append(rule)

    sub("bearer-token", _BEARER, r"\g<1>" + REDACTED)
    sub("url-credentials", _URL_CREDENTIALS, r"\g<1>\g<2>:" + REDACTED + "@")
    sub("api-key-shape", _KEY_SHAPES, REDACTED)
    sub("credential-assignment", _ASSIGNMENT, r"\g<1>" + REDACTED)
    sub("email-address", _EMAIL, EMAIL_REDACTED)
    return text, fired


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _check_scalar(value: object, where: str) -> None:
    if value is None or isinstance(value, bool | int | str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{where}: non-finite float is not a JSON value")
        return
    raise TypeError(f"{where}: unsupported value type {type(value).__name__}")


def _walk(value: object, pointer: str, depth: int, found: list[Redaction]) -> object:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"{pointer or '/'}: nesting deeper than {MAX_DEPTH}")
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"{pointer or '/'}: object keys must be str, not {type(key).__name__}")
        out: dict[str, object] = {}
        for key in sorted(value):
            child_pointer = f"{pointer}/{_escape_pointer(key)}"
            child = value[key]
            if _is_secret_key(key) and child is not None and isinstance(child, _SCALAR_TYPES):
                out[key] = REDACTED
                found.append(Redaction(child_pointer, "secret-field"))
            else:
                out[key] = _walk(child, child_pointer, depth + 1, found)
        return out
    if isinstance(value, list):
        items: list[object] = []
        for index, item in enumerate(value):
            items.append(_walk(item, f"{pointer}/{index}", depth + 1, found))
        return items
    if isinstance(value, str):
        new, rules = _redact_string(value)
        found.extend(Redaction(pointer or "/", rule) for rule in rules)
        return new
    _check_scalar(value, pointer or "/")
    return value


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Return a redacted copy of a JSON-like log ``record`` and the redactions made.

    Raises ``TypeError`` for a non-mapping record, non-str keys or unsupported
    value types, and ``LogRedactError`` (a ``ValueError``) for non-finite
    floats or nesting deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    found: list[Redaction] = []
    out = _walk(dict(record), "", 0, found)
    assert isinstance(out, dict)
    return RedactionResult(record=out, redactions=tuple(found))


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"invalid JSON constant {name}")


def redact_json_line(line: str) -> str:
    """Redact one serialized JSON object and return it as compact JSON with sorted keys.

    Raises ``TypeError`` if ``line`` is not a str and ``LogRedactError`` if it
    is not a JSON object or cannot be processed.
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON line must hold an object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    try:
        return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"cannot serialize redacted record: {exc}") from exc

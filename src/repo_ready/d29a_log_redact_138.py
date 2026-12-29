"""Redact credentials from structured JSON log records (variant d29a-138).

Public API:

- ``redact_text(text)`` replaces bearer tokens, well-known API key shapes,
  credentials embedded in URLs, ``key=value`` / ``key: value`` secrets and
  email addresses inside a string.
- ``redact_record(record)`` walks a JSON-compatible mapping and redacts every
  string value with ``redact_text``. Values stored under secret-named keys
  (``authorization``, ``password``, ``api_key``, ``*_token``, ...) are replaced
  as a whole. Returns a ``RedactionResult``.
- ``redact_json_line(line)`` redacts one JSON object given as text and returns
  it re-serialised with sorted keys and compact separators.
- ``redact_jsonl(text)`` applies ``redact_json_line`` to every non-blank line.

Invalid argument types raise ``TypeError``; invalid values (malformed JSON,
non-finite numbers, nesting too deep, unsupported values) raise
``LogRedactError``, a ``ValueError`` subclass. Only the Python standard library
is used and all output is deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_jsonl",
    "redact_record",
    "redact_text",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 32

# Keys whose values are secrets regardless of content (normalised: lower case,
# '-' and ' ' replaced by '_').
_SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_key",
        "private_key",
        "credentials",
        "cookie",
        "set_cookie",
    }
)
_SENSITIVE_SUFFIXES: Final[tuple[str, ...]] = ("_token", "_secret", "_password", "_api_key", "_apikey")

_URL_CREDENTIALS = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=\-]+")
_TOKEN_SHAPES = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[bpars]-[A-Za-z0-9\-]{10,})\b"
)
_KEY_VALUE = re.compile(
    r"(?i)\b(api[_\-]?key|apikey|access[_\-]?token|refresh[_\-]?token|client[_\-]?secret"
    r"|password|passwd|secret|token)"
    r"(?P<sep>\s*[=:]\s*)(?P<quote>[\"']?)[^\s\"',;&]+(?P=quote)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or line has an invalid value."""


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """A redacted record and the number of values that were changed."""

    value: dict[str, object] = field(default_factory=dict)
    redactions: int = 0


def redact_text(text: str) -> str:
    """Return ``text`` with credential-like substrings replaced by ``REDACTED``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    out = _URL_CREDENTIALS.sub(lambda m: m.group("scheme") + REDACTED + "@", text)
    out = _BEARER.sub("Bearer " + REDACTED, out)
    out = _TOKEN_SHAPES.sub(REDACTED, out)
    out = _KEY_VALUE.sub(lambda m: m.group(1) + m.group("sep") + m.group("quote") + REDACTED + m.group("quote"), out)
    out = _EMAIL.sub(REDACTED, out)
    return out


def _is_sensitive_key(key: str) -> bool:
    normalised = key.strip().lower().replace("-", "_").replace(" ", "_")
    return normalised in _SENSITIVE_KEYS or normalised.endswith(_SENSITIVE_SUFFIXES)


class _Walker:
    def __init__(self) -> None:
        self.redactions = 0

    def value(self, value: object, depth: int) -> object:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
        if isinstance(value, str):
            new = redact_text(value)
            if new != value:
                self.redactions += 1
            return new
        if isinstance(value, bool) or value is None or isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError("non-finite float is not valid JSON")
            return value
        if isinstance(value, Mapping):
            return self.mapping(value, depth)
        if isinstance(value, (list, tuple)):
            return [self.value(item, depth + 1) for item in value]
        raise TypeError(f"unsupported value type: {type(value).__name__}")

    def mapping(self, record: Mapping[object, object], depth: int) -> dict[str, object]:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels")
        out: dict[str, object] = {}
        for key, item in record.items():
            if not isinstance(key, str):
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
            if _is_sensitive_key(key) and item is not None:
                # Validate the hidden value (types, depth) with a throwaway walker.
                _Walker().value(item, depth + 1)
                out[key] = REDACTED
                self.redactions += 1
            else:
                out[key] = self.value(item, depth + 1)
        return out


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Redact a JSON-compatible mapping without modifying the input.

    Keys keep their input order. Raises ``TypeError`` for a non-mapping input,
    non-str keys or unsupported value types, and ``LogRedactError`` for
    non-finite floats or nesting deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    walker = _Walker()
    value = walker.mapping(record, 0)
    return RedactionResult(value=value, redactions=walker.redactions)


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"invalid JSON constant: {name}")


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text; return sorted, compact JSON.

    Raises ``TypeError`` for a non-str argument and ``LogRedactError`` when the
    text is not a single JSON object.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError("JSON log line must be an object")
    result = redact_record(parsed)
    return json.dumps(result.value, sort_keys=True, separators=(",", ":"))


def redact_jsonl(text: str) -> list[str]:
    """Redact every non-blank line of JSON Lines ``text``.

    Empty text yields an empty list. Blank or whitespace-only lines are skipped.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return [redact_json_line(line) for line in text.splitlines() if line.strip()]

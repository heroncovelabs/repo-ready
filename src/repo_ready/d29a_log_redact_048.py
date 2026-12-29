"""Redact credentials from structured JSON log records (variant d29a-048).

Public API:

- ``redact_text(text)`` redacts secrets inside one string and returns a
  ``TextRedaction`` with the replacement count.
- ``redact_record(record)`` walks a mapping (a parsed JSON log record) and
  returns a ``RecordRedaction`` holding a new dict. Values under sensitive
  keys (``password``, ``authorization``, ``api_key``, ...) are replaced
  outright; string values are scanned with ``redact_text``.
- ``redact_json_line(line)`` parses one JSON object line, redacts it and
  returns the compact JSON text (key order preserved).

Redacted pieces: bearer tokens, credentials embedded in URLs, well-known token
shapes (AWS access key ids, GitHub, Slack and ``sk-`` style keys), key/value
pairs whose key names an API key, secret, token or password, and email
addresses.

Only the Python standard library is used. Output is deterministic: patterns
run in a fixed order and redacting already-redacted output changes nothing.
Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (right type,
wrong content such as non-finite floats, cycles, or excessive nesting).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Union

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "JsonValue",
    "RecordRedaction",
    "TextRedaction",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 64

JsonValue = Union[None, bool, int, float, str, list, dict]

# Key names (lower-cased, '-' folded to '_') whose non-null values are always
# redacted, whatever they contain.
SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "cookie",
        "set_cookie",
        "password",
        "passwd",
        "pwd",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "api_key",
        "apikey",
        "x_api_key",
        "private_key",
        "credential",
        "credentials",
    }
)

_URL_CREDENTIALS = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@:]+(?::[^\s/@]*)?@")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]+=*")
_TOKEN_SHAPES = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b"
    r"|\bghp_[A-Za-z0-9]{36}\b"
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
    r"|\bsk-[A-Za-z0-9_\-]{20,}"
)
_KEY_VALUE = re.compile(
    r"(?i)\b([\w\-]*(?:api[_\-]?key|apikey|secret|token|password|passwd)[\w\-]*)"
    r"(\"?'?\s*[:=]\s*[\"']?)([^\s\"',;&]+)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: the cleaned text and how many spans changed."""

    text: str
    count: int


@dataclass(frozen=True)
class RecordRedaction:
    """Result of ``redact_record``: the cleaned record and total replacements."""

    record: dict[str, JsonValue] = field(default_factory=dict)
    count: int = 0


class _Counter:
    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 0


def _substitute(
    pattern: re.Pattern[str],
    text: str,
    counter: _Counter,
    repl: Callable[[re.Match[str]], str | None],
) -> str:
    """Replace each match where ``repl`` returns a string; ``None`` keeps the match."""

    def _one(match: re.Match[str]) -> str:
        new = repl(match)
        if new is None:
            return match.group(0)
        counter.count += 1
        return new

    return pattern.sub(_one, text)


def _redact_into(text: str, counter: _Counter) -> str:
    def url(m: re.Match[str]) -> str:
        return f"{m.group('scheme')}{REDACTED}@"

    def bearer(m: re.Match[str]) -> str:
        return f"Bearer {REDACTED}"

    def shape(m: re.Match[str]) -> str:
        return REDACTED

    def key_value(m: re.Match[str]) -> str | None:
        if m.group(3) == REDACTED:
            return None
        return f"{m.group(1)}{m.group(2)}{REDACTED}"

    def email(m: re.Match[str]) -> str:
        return REDACTED

    text = _substitute(_URL_CREDENTIALS, text, counter, url)
    text = _substitute(_BEARER, text, counter, bearer)
    text = _substitute(_TOKEN_SHAPES, text, counter, shape)
    text = _substitute(_KEY_VALUE, text, counter, key_value)
    text = _substitute(_EMAIL, text, counter, email)
    return text


def redact_text(text: str) -> TextRedaction:
    """Redact secrets in ``text``.

    Raises ``TypeError`` if ``text`` is not a ``str``.
    """
    if type(text) is not str:
        raise TypeError(f"text must be str, not {type(text).__name__}")
    counter = _Counter()
    cleaned = _redact_into(text, counter)
    return TextRedaction(text=cleaned, count=counter.count)


def _is_sensitive_key(key: str) -> bool:
    return key.lower().replace("-", "_") in SENSITIVE_KEYS


def _clean_value(value: object, counter: _Counter, depth: int, stack: list[int]) -> JsonValue:
    if value is None or type(value) is bool or type(value) is int:
        return value  # type: ignore[return-value]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite float is not a valid JSON value")
        return value
    if type(value) is str:
        return _redact_into(value, counter)
    if isinstance(value, Mapping):
        return _clean_mapping(value, counter, depth + 1, stack)
    if type(value) is list or type(value) is tuple:
        return _clean_sequence(value, counter, depth + 1, stack)
    raise TypeError(f"unsupported value type: {type(value).__name__}")


def _clean_sequence(
    seq: list | tuple, counter: _Counter, depth: int, stack: list[int]
) -> list[JsonValue]:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds {MAX_DEPTH} levels")
    if id(seq) in stack:
        raise ValueError("record contains a reference cycle")
    stack.append(id(seq))
    try:
        return [_clean_value(item, counter, depth, stack) for item in seq]
    finally:
        stack.pop()


def _clean_mapping(
    record: Mapping, counter: _Counter, depth: int, stack: list[int]
) -> dict[str, JsonValue]:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds {MAX_DEPTH} levels")
    if id(record) in stack:
        raise ValueError("record contains a reference cycle")
    stack.append(id(record))
    try:
        out: dict[str, JsonValue] = {}
        for key, value in record.items():
            if type(key) is not str:
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
            if _is_sensitive_key(key) and value is not None and not isinstance(
                value, (Mapping, list, tuple)
            ):
                counter.count += 1
                out[key] = REDACTED
            else:
                out[key] = _clean_value(value, counter, depth, stack)
        return out
    finally:
        stack.pop()


def redact_record(record: Mapping[str, object]) -> RecordRedaction:
    """Return a redacted copy of a structured log record.

    The input is not modified. Raises ``TypeError`` for a non-mapping record,
    non-str keys, or unsupported value types, and ``ValueError`` for
    non-finite floats, reference cycles, or nesting deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counter = _Counter()
    cleaned = _clean_mapping(record, counter, 0, [])
    return RecordRedaction(record=cleaned, count=counter.count)


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return it as compact JSON text.

    Raises ``TypeError`` if ``line`` is not a ``str``; ``ValueError`` if it is
    not a single JSON object (including NaN/Infinity literals and oversized
    nesting).
    """
    if type(line) is not str:
        raise TypeError(f"line must be str, not {type(line).__name__}")

    def reject_constant(name: str) -> None:
        raise ValueError(f"non-finite constant {name} is not valid JSON")

    try:
        parsed = json.loads(line, parse_constant=reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON log line must be an object")
    result = redact_record(parsed)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"))

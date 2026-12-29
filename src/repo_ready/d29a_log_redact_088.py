"""Deterministic redaction of secrets in structured JSON log records (d29a-088).

Public API:

- ``redact_text(text)`` redacts bearer tokens, API keys, ``sk-`` style keys,
  credentials embedded in URLs, and email addresses inside one string and
  returns a ``TextRedaction`` with the new text and the number of substitutions.
- ``redact_log_record(record)`` walks a JSON-compatible mapping. Values whose
  key is secret-named (``password``, ``token``, ``authorization``, ``api_key``,
  ...) are replaced by ``REDACTED`` whatever their type; every other string is
  passed through ``redact_text``. Returns a ``RedactedRecord``.
- ``redact_json_line(line)`` parses one JSON object line, redacts it and
  returns canonical JSON (sorted keys, compact separators).

Invalid input raises ``LogRedactError`` (a ``ValueError``) for bad values and
``TypeError`` for values of the wrong type. Only the Python standard library
is used, and output is fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactedRecord",
    "TextRedaction",
    "redact_json_line",
    "redact_log_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_API_KEY = "[REDACTED_API_KEY]"
MAX_DEPTH = 64

_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "secret",
        "session",
        "token",
    }
)
_SECRET_KEY_SUFFIXES = ("_token", "_secret", "_password", "_api_key", "_apikey")

# key=value / key: value pairs whose key names a secret. Group 1 keeps the key
# and separator, group 2 is the value that gets replaced.
_KEY_VALUE_RE = re.compile(
    r"""((?:x-)?api[_-]?key|access[_-]?token|secret|password|passwd|token)(["']?\s*[:=]\s*["']?)((?!\[REDACTED\])[^\s"',;&]+)""",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_URL_CREDS_RE = re.compile(r"([a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log line or record is malformed or not redactable."""


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: the redacted text and substitution count."""

    text: str
    substitutions: int


@dataclass(frozen=True)
class RedactedRecord:
    """Result of ``redact_log_record``: a new record and the number of redactions."""

    record: dict[str, Any] = field(default_factory=dict)
    redactions: int = 0


def _check_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise LogRedactError(f"{what} is not valid Unicode text") from exc
    return value


def redact_text(text: str) -> TextRedaction:
    """Redact secrets and emails in one string.

    Raises TypeError if ``text`` is not a str, LogRedactError if it holds
    lone surrogates.
    """
    value = _check_str(text, "text")
    total = 0
    value, count = _KEY_VALUE_RE.subn(lambda m: m.group(1) + m.group(2) + REDACTED, value)
    total += count
    value, count = _BEARER_RE.subn("Bearer " + REDACTED, value)
    total += count
    value, count = _URL_CREDS_RE.subn(lambda m: m.group(1) + m.group(2) + ":" + REDACTED + "@", value)
    total += count
    value, count = _SK_KEY_RE.subn(REDACTED_API_KEY, value)
    total += count
    value, count = _EMAIL_RE.subn(REDACTED_EMAIL, value)
    total += count
    return TextRedaction(text=value, substitutions=total)


def _is_secret_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return normalized in _SECRET_KEYS or normalized.endswith(_SECRET_KEY_SUFFIXES)


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{path}: non-finite float is not allowed")
        return
    if isinstance(value, str):
        _check_str(value, path)
        return
    raise TypeError(f"{path}: unsupported value type {type(value).__name__}")


def _redact_value(value: object, path: str, depth: int, counter: list[int]) -> Any:
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth, counter)
    if isinstance(value, list | tuple):
        if depth + 1 > MAX_DEPTH:
            raise LogRedactError(f"{path}: nesting deeper than {MAX_DEPTH} levels")
        return [_redact_value(item, f"{path}[{i}]", depth + 1, counter) for i, item in enumerate(value)]
    _check_scalar(value, path)
    if isinstance(value, str):
        result = redact_text(value)
        counter[0] += result.substitutions
        return result.text
    return value


def _redact_mapping(record: Mapping[Any, Any], path: str, depth: int, counter: list[int]) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"{path}: nesting deeper than {MAX_DEPTH} levels")
    out: dict[str, Any] = {}
    for key in sorted(record, key=lambda k: k if isinstance(k, str) else repr(k)):
        if not isinstance(key, str):
            raise TypeError(f"{path}: keys must be str, not {type(key).__name__}")
        _check_str(key, f"{path} key")
        child_path = f"{path}.{key}" if path else key
        if _is_secret_key(key):
            out[key] = REDACTED
            counter[0] += 1
        else:
            out[key] = _redact_value(record[key], child_path, depth + 1, counter)
    return out


def redact_log_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Return a redacted copy of a JSON-compatible log record.

    Keys are emitted in sorted order. Raises TypeError if ``record`` is not a
    mapping or holds an unsupported value type, and LogRedactError for invalid
    values (non-finite floats, too deep nesting, lone surrogates).
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counter = [0]
    redacted = _redact_mapping(record, "", 0, counter)
    return RedactedRecord(record=redacted, redactions=counter[0])


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"invalid JSON constant {name}")


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return canonical JSON text.

    Raises TypeError if ``line`` is not a str, and LogRedactError if it is not
    a JSON object or holds values that cannot be redacted.
    """
    text = _check_str(line, "line")
    try:
        parsed = json.loads(text, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise LogRedactError("JSON nesting too deep") from exc
    except ValueError as exc:
        raise LogRedactError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError("JSON log line must be an object")
    redacted = redact_log_record(parsed).record
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

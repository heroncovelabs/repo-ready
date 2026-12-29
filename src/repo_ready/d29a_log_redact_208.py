"""Deterministic redaction of secrets and personal identifiers in JSON log records.

Public API:

- ``redact_text(text)`` redacts bearer tokens, well-known API key shapes,
  ``key=value`` style API keys / passwords, credentials embedded in URLs and
  e-mail addresses in a single string.
- ``redact_record(record)`` walks a JSON-like mapping (dict/list/str/int/float/
  bool/None), redacts every string with ``redact_text``, and replaces the value
  of any secret-named key (``password``, ``token``, ``api_key``,
  ``authorization``, ...) with ``REDACTED``. Returns a ``RedactionResult``.
- ``redact_json_line(line)`` redacts one JSON object encoded as a string and
  returns it re-serialised with sorted keys and compact separators.
- ``redact_log_records(records)`` applies ``redact_record`` to a sequence of
  records and returns the results in input order.

Invalid input raises ``LogRedactionError`` (a ``ValueError``). Only the Python
standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactionError",
    "RedactionResult",
    "redact_json_line",
    "redact_log_records",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "session",
    "token",
)


class LogRedactionError(ValueError):
    """Raised when a log record, line or text argument is malformed."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and the number of values that were replaced."""

    record: dict[str, Any] = field(default_factory=dict)
    redaction_count: int = 0


# Token shapes that are secret wherever they appear.
_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
)
_BEARER = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]{8,}")
_KEY_VALUE = re.compile(
    r"(?i)(?P<key>\b(?:api[_-]?key|x-api-key|access[_-]?token|auth[_-]?token|client[_-]?secret"
    r"|password|passwd|secret)\b[\"']?\s*[:=]\s*[\"']?)(?P<value>[^\s\"',;&}]+)"
)
_URL_CREDENTIALS = re.compile(r"(?P<pre>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise LogRedactionError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _substitute(
    text: str, pattern: re.Pattern[str], replace: Callable[[re.Match[str]], str | None]
) -> tuple[str, int]:
    """Replace matches where ``replace`` returns a string; return new text and change count."""
    count = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal count
        new = replace(match)
        if new is None:
            return match.group(0)
        count += 1
        return new

    return pattern.sub(_repl, text), count


def _redact_text_counted(text: str) -> tuple[str, int]:
    total = 0
    for pattern in _TOKEN_PATTERNS:
        text, n = _substitute(text, pattern, lambda _m: REDACTED)
        total += n
    text, n = _substitute(text, _BEARER, lambda m: f"{m.group(1)} {REDACTED}")
    total += n

    def _kv(m: re.Match[str]) -> str | None:
        return None if m.group("value") == REDACTED else m.group("key") + REDACTED

    text, n = _substitute(text, _KEY_VALUE, _kv)
    total += n
    text, n = _substitute(text, _URL_CREDENTIALS, lambda m: None if m.group("value") == REDACTED else m.group("pre") + REDACTED)
    total += n
    text, n = _substitute(text, _EMAIL, lambda _m: REDACTED)
    total += n
    return text, total


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, credentials and e-mail addresses redacted."""
    return _redact_text_counted(_check_text(text, "text"))[0]


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _walk(value: Any, path: str, depth: int, stack: set[int]) -> tuple[Any, int]:
    if depth > MAX_DEPTH:
        raise LogRedactionError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, bool | int):
        return value, 0
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise LogRedactionError(f"non-finite float at {path}")
        return value, 0
    if isinstance(value, str):
        new, n = _redact_text_counted(value)
        return new, n
    if isinstance(value, Mapping | list | tuple):
        if id(value) in stack:
            raise LogRedactionError(f"cyclic reference at {path}")
        stack.add(id(value))
        try:
            if isinstance(value, Mapping):
                out: dict[str, Any] = {}
                total = 0
                for key in value:
                    if not isinstance(key, str):
                        raise LogRedactionError(f"record key at {path} must be a str, not {type(key).__name__}")
                    child = value[key]
                    child_path = f"{path}.{key}" if path else key
                    new_key, kn = _redact_text_counted(key)
                    total += kn
                    if _is_secret_key(key) and child is not None and not isinstance(child, Mapping | list | tuple):
                        new_child: Any = REDACTED
                        total += 1
                    else:
                        new_child, cn = _walk(child, child_path, depth + 1, stack)
                        total += cn
                    out[new_key] = new_child
                return out, total
            items: list[Any] = []
            total = 0
            for index, child in enumerate(value):
                new_child, cn = _walk(child, f"{path}[{index}]", depth + 1, stack)
                items.append(new_child)
                total += cn
            return items, total
        finally:
            stack.discard(id(value))
    raise LogRedactionError(f"unsupported value type {type(value).__name__} at {path or '<root>'}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted deep copy of a JSON-like log ``record`` plus the number of replacements."""
    if not isinstance(record, Mapping):
        raise LogRedactionError(f"record must be a mapping, not {type(record).__name__}")
    data, count = _walk(record, "", 0, set())
    return RedactionResult(record=data, redaction_count=count)


def _reject_constant(name: str) -> Any:
    raise LogRedactionError(f"non-standard JSON constant {name}")


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return it serialised with sorted keys and compact separators."""
    text = _check_text(line, "line")
    try:
        parsed = json.loads(text, parse_constant=_reject_constant)
    except LogRedactionError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactionError(f"malformed JSON line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactionError(f"JSON line must hold an object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    try:
        return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactionError(f"record cannot be serialised: {exc}") from exc


def redact_log_records(records: Sequence[Mapping[str, Any]]) -> tuple[RedactionResult, ...]:
    """Redact each record in ``records`` and return the results in input order."""
    if isinstance(records, str | bytes | bytearray) or not isinstance(records, Sequence):
        raise LogRedactionError(f"records must be a sequence of mappings, not {type(records).__name__}")
    results: list[RedactionResult] = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record))
        except LogRedactionError as exc:
            raise LogRedactionError(f"record {index}: {exc}") from exc
    return tuple(results)

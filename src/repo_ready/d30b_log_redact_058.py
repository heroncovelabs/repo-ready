"""Redact credentials from structured (JSON) log records.

Variant d30b-058 of the log redaction utility. Public API:

- ``redact_text(text)``: redact a single string. Bearer tokens, URL
  credentials (``scheme://user:password@host``), well-known API key shapes,
  ``api_key=`` / ``password:`` style assignments and email addresses are
  replaced with ``REDACTED``.
- ``redact_record(record)``: redact a mapping, walking nested mappings and
  sequences. String values go through ``redact_text``; a value stored under a
  secret-looking key (``password``, ``api_key``, ``token``, ``authorization``,
  ...) is replaced entirely. Returns a ``RedactionResult`` listing the JSON
  pointer paths that were changed, in traversal order.
- ``redact_records(records)``: ``redact_record`` for each item of a list or
  tuple, preserving order.
- ``redact_json_line(line)``: parse one JSON object from text, redact it and
  serialize it back with sorted keys and compact separators.

Invalid input raises ``TypeError`` when a value has the wrong Python type
(non-string keys, unsupported objects, non-string arguments) and
``LogRedactError`` (a ``ValueError``) for malformed content: invalid JSON, a
top-level value that is not an object, circular structures and nesting deeper
than ``MAX_DEPTH``. Only the standard library is used and results are fully
deterministic.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "JsonValue",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

JsonValue = Union[None, bool, int, float, str, list, dict]


class LogRedactError(ValueError):
    """Raised for malformed log content: bad JSON, wrong top-level type, cycles, excessive depth."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the JSON pointer paths that were changed.

    ``record`` is a new dict; the input is never mutated. ``paths`` holds one
    entry per redacted value (for example ``/user/password`` or ``/items/0``)
    in traversal order.
    """

    record: dict[str, JsonValue]
    paths: tuple[str, ...] = field(default=())

    @property
    def count(self) -> int:
        """Number of redacted values."""
        return len(self.paths)


# (pattern, replacement) pairs applied in order to every string.
_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # scheme://user:password@host -> keep user and host, hide the password.
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(@)"), r"\g<1>" + REDACTED + r"\g<2>"),
    # Bearer tokens: keep the scheme word, hide the token.
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/-]{8,}=*"), r"\g<1>" + REDACTED),
    # Well-known API key and access token shapes.
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), REDACTED),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), REDACTED),
    # key=value / key: value assignments with secret-looking names.
    (
        re.compile(
            r"(?i)((?<![A-Za-z0-9])(?:api[_-]?key|access[_-]?key|private[_-]?key|secret|token|password|passwd)"
            r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',;&]+"
        ),
        r"\g<1>" + REDACTED,
    ),
    # Email addresses.
    (re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), REDACTED),
)

# Compacted (lower-case, alphanumeric-only) key fragments that mark a value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _redact_string(text: str) -> tuple[str, int]:
    total = 0
    for pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total


def redact_text(text: str) -> str:
    """Return ``text`` with credentials and email addresses replaced by ``REDACTED``.

    Raises ``TypeError`` when ``text`` is not a ``str``.
    """
    return _redact_string(_check_text(text, "text"))[0]


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _escape_pointer(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _walk(value: object, path: str, depth: int, active: set[int], paths: list[str]) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float)):
        return value  # type: ignore[return-value]
    if isinstance(value, str):
        redacted, count = _redact_string(value)
        if count:
            paths.append(path)
        return redacted
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path or '/'}")
    if isinstance(value, Mapping):
        if id(value) in active:
            raise LogRedactError(f"circular reference at {path or '/'}")
        active.add(id(value))
        try:
            out: dict[str, JsonValue] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"record keys must be str, not {type(key).__name__}")
                child = f"{path}/{_escape_pointer(key)}"
                if item is not None and _is_secret_key(key):
                    out[key] = REDACTED
                    paths.append(child)
                else:
                    out[key] = _walk(item, child, depth + 1, active, paths)
            return out
        finally:
            active.discard(id(value))
    if isinstance(value, (list, tuple)):
        if id(value) in active:
            raise LogRedactError(f"circular reference at {path or '/'}")
        active.add(id(value))
        try:
            items: list[JsonValue] = []
            for index, item in enumerate(value):
                items.append(_walk(item, f"{path}/{index}", depth + 1, active, paths))
            return items
        finally:
            active.discard(id(value))
    raise TypeError(f"unsupported value type at {path or '/'}: {type(value).__name__}")


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Redact a structured log record without mutating it.

    Raises ``TypeError`` when ``record`` is not a mapping, has a non-string key
    anywhere, or contains an unsupported value type. Raises ``LogRedactError``
    for circular references or nesting deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    paths: list[str] = []
    redacted = _walk(record, "", 0, set(), paths)
    assert isinstance(redacted, dict)  # a Mapping always walks to a dict
    return RedactionResult(record=redacted, paths=tuple(paths))


def redact_records(records: list[Mapping[str, object]] | tuple[Mapping[str, object], ...]) -> list[RedactionResult]:
    """Redact each record of a list or tuple, preserving order.

    Raises ``TypeError`` when ``records`` is not a list or tuple, or when any
    item is not a mapping (the error names the item index).
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, not {type(records).__name__}")
    results: list[RedactionResult] = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record))
        except TypeError as exc:
            raise TypeError(f"records[{index}]: {exc}") from exc
    return results


def redact_json_line(line: str) -> str:
    """Redact one JSON object given as text and return compact JSON with sorted keys.

    Raises ``TypeError`` when ``line`` is not a ``str``. Raises ``LogRedactError``
    when ``line`` is not valid JSON, when its top-level value is not an object,
    or when the record is circular or too deep (cannot occur for parsed JSON
    but is checked by ``redact_record`` anyway).
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        raise LogRedactError(f"invalid JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"))

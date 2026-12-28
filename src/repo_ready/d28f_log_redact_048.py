"""Redact secrets from structured JSON log records (variant d28f-048).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with a report of what was redacted:

- values under secret-named keys (``password``, ``api_key``, ``Authorization``,
  ``sessionToken``, ...) are replaced wholesale, unless they are ``null``, a
  boolean or an empty string;
- inside every other string, bearer tokens, well-known API key shapes (AWS,
  GitHub, Slack, ``sk-`` keys), passwords embedded in URLs, inline
  ``password=...`` style assignments and email addresses are replaced.

``redact_json_line(line)`` does the same for one JSON-lines log entry and
re-serialises it with sorted keys. Output is fully deterministic: object keys
are emitted in sorted order and redactions are reported sorted by path and
rule. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passphrase",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_SECRET_ASSIGNMENT_NAMES = r"(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)"

# (rule, pattern, replacement) applied in order to every string value outside secret-named keys.
# URL credentials run before emails so ``user:pass@host`` is not mistaken for an address.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("bearer-token", re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE), rf"\1 {REDACTED}"),
    ("api-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), REDACTED),
    ("api-key", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"), REDACTED),
    ("api-key", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"), REDACTED),
    ("api-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), REDACTED),
    (
        "url-credential",
        re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+@", re.IGNORECASE),
        rf"\1{REDACTED}@",
    ),
    (
        "credential-assignment",
        re.compile(rf"\b([\w.-]*{_SECRET_ASSIGNMENT_NAMES}\s*[=:]\s*)(?!\[REDACTED\]|Bearer\s)[^\s,;&\"']+", re.IGNORECASE),
        rf"\1{REDACTED}",
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), REDACTED),
)


class LogRedactError(ValueError):
    """Raised when a log record or option is invalid."""


@dataclass(frozen=True)
class Redaction:
    """One rule that fired at one location, addressed by a JSON Pointer."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the sorted redactions applied to it."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...]


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def _redact_string(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for rule, pattern, replacement in _TEXT_RULES:
        text, hits = pattern.subn(replacement, text)
        if hits:
            counts[rule] = counts.get(rule, 0) + hits
    return text, counts


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, credentials and emails redacted."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    return _redact_string(text)[0]


def _redact_value(value: object, path: str, depth: int, max_depth: int, found: list[Redaction]) -> object:
    if depth > max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth={max_depth} at {path or '/'}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return value
    if isinstance(value, str):
        redacted, counts = _redact_string(value)
        found.extend(Redaction(path, rule, count) for rule, count in counts.items())
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, _pointer(path, index), depth + 1, max_depth, found) for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"object keys must be strings, got {type(key).__name__} at {path or '/'}")
        for key in sorted(value):
            child_path = _pointer(path, key)
            child = value[key]
            if _is_secret_key(key) and child is not None and not isinstance(child, bool) and child != "":
                # Validate the discarded value too, so malformed records never pass silently.
                _redact_value(child, child_path, depth + 1, max_depth, [])
                result[key] = REDACTED
                found.append(Redaction(child_path, "secret-key", 1))
            else:
                result[key] = _redact_value(child, child_path, depth + 1, max_depth, found)
        return result
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")


def _check_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise LogRedactError(f"max_depth must be a positive integer, got {max_depth!r}")
    return max_depth


def redact_record(record: Mapping[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Return a redacted, key-sorted copy of ``record`` and the redactions applied.

    ``record`` must be a mapping of JSON-compatible values (``None``, booleans,
    integers, finite floats, strings, lists/tuples and string-keyed mappings)
    nested at most ``max_depth`` levels below the top-level object.
    """
    depth_limit = _check_max_depth(max_depth)
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    found: list[Redaction] = []
    redacted = _redact_value(record, "", 0, depth_limit, found)
    assert isinstance(redacted, dict)
    return RedactionResult(redacted, tuple(sorted(found, key=lambda item: (item.path, item.rule))))


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r} in log record")
        result[key] = value
    return result


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Redact one JSON-lines log entry and return it re-serialised with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("log line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"log line is not valid JSON: {exc.msg}") from exc
    if not isinstance(record, dict):
        raise LogRedactError(f"log line must hold a JSON object, got {type(record).__name__}")
    result = redact_record(record, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

"""Redact secrets from structured JSON log records (variant d30b-228).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with one ``RedactionHit`` per redacted location:

- values under secret-named keys (``password``, ``api_key``, ``Authorization``,
  ``sessionToken``, ...) are replaced wholesale, whatever their type;
- inside every other string value, bearer tokens, credentials embedded in URLs,
  ``key=value`` credential pairs, well-known API key shapes and email addresses
  are replaced in place.

``redact_json_line(line)`` does the same for one serialized JSON log line and
returns canonical JSON (sorted keys, compact separators).

Malformed input raises ``LogRedactError``. Output is fully deterministic:
object keys are emitted in sorted order and hits are sorted by path and rule.
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionHit",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
_MAX_DEPTH_LIMIT = 256

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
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
    "token",
)
_EXTRA_KEY_SHAPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

# (rule, pattern, replacement) applied in this order to every non-secret string value.
_STRING_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("bearer-token", re.compile(r"\b(?P<keep>Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE), r"\g<keep>" + REDACTED),
    (
        "url-credentials",
        re.compile(r"\b(?P<keep>[a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(?=@)", re.IGNORECASE),
        r"\g<keep>" + REDACTED,
    ),
    (
        "credential-pair",
        re.compile(
            r"\b(?P<keep>(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\s*[=:]\s*)"
            r"(?!\[REDACTED\])[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        r"\g<keep>" + REDACTED,
    ),
    (
        "api-key",
        re.compile(
            r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}|gh[oprsu]_[A-Za-z0-9]{36,}|xox[abposr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{20,})\b"
        ),
        REDACTED,
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), REDACTED),
)


class LogRedactError(ValueError):
    """Raised for malformed log records, lines or options."""


@dataclass(frozen=True)
class RedactionHit:
    """One redacted location: ``path`` is an RFC 6901 JSON pointer, ``count`` the replacements made."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record (keys in sorted order) and the hits that produced it."""

    record: dict[str, Any]
    hits: tuple[RedactionHit, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.hits)


def _compact(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _pointer(parent: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def _validate_extra_keys(extra_keys: Iterable[str]) -> tuple[str, ...]:
    if isinstance(extra_keys, (str, bytes)) or not isinstance(extra_keys, Iterable):
        raise LogRedactError("extra_keys must be an iterable of key names")
    compacted = []
    for key in extra_keys:
        if not isinstance(key, str) or not _EXTRA_KEY_SHAPE.fullmatch(key):
            raise LogRedactError(f"invalid extra key name: {key!r}")
        compacted.append(_compact(key))
    return tuple(sorted(set(compacted)))


def _validate_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise LogRedactError("max_depth must be an integer")
    if not 1 <= max_depth <= _MAX_DEPTH_LIMIT:
        raise LogRedactError(f"max_depth must be between 1 and {_MAX_DEPTH_LIMIT}")


class _Redactor:
    def __init__(self, secret_fragments: tuple[str, ...], max_depth: int) -> None:
        self.secret_fragments = secret_fragments
        self.max_depth = max_depth
        self.hits: list[RedactionHit] = []

    def is_secret_key(self, key: str) -> bool:
        compact = _compact(key)
        return any(fragment in compact for fragment in self.secret_fragments)

    def value(self, value: Any, path: str, depth: int) -> Any:
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite number at {path or '/'}")
            return value
        if isinstance(value, str):
            return self.string(value, path)
        if isinstance(value, Mapping):
            return self.mapping(value, path, depth + 1)
        if isinstance(value, list):
            self.check_depth(path, depth + 1)
            return [self.value(item, _pointer(path, index), depth + 1) for index, item in enumerate(value)]
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")

    def check_depth(self, path: str, depth: int) -> None:
        if depth > self.max_depth:
            raise LogRedactError(f"record nested deeper than {self.max_depth} at {path or '/'}")

    def mapping(self, mapping: Mapping[Any, Any], path: str, depth: int) -> dict[str, Any]:
        self.check_depth(path, depth)
        for key in mapping:
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
        result: dict[str, Any] = {}
        for key in sorted(mapping):
            child = _pointer(path, key)
            if self.is_secret_key(key):
                # Still validate what is being discarded so malformed records never pass silently;
                # a throwaway redactor keeps hits inside the discarded value out of the report.
                _Redactor(self.secret_fragments, self.max_depth).value(mapping[key], child, depth)
                result[key] = REDACTED
                self.hits.append(RedactionHit(child, "secret-key", 1))
            else:
                result[key] = self.value(mapping[key], child, depth)
        return result

    def string(self, text: str, path: str) -> str:
        for rule, pattern, replacement in _STRING_RULES:
            text, count = pattern.subn(replacement, text)
            if count:
                self.hits.append(RedactionHit(path, rule, count))
        return text


def redact_record(
    record: Mapping[str, Any],
    *,
    extra_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> RedactionResult:
    """Return a redacted copy of ``record`` and the sorted hits.

    ``record`` must be a mapping with string keys whose values are JSON types
    (``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list``, mapping).
    ``extra_keys`` adds key names treated as secret, matched like the built-in
    fragments. ``max_depth`` bounds container nesting (the record itself is 1).
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, not {type(record).__name__}")
    fragments = _SECRET_KEY_FRAGMENTS + _validate_extra_keys(extra_keys)
    _validate_max_depth(max_depth)
    redactor = _Redactor(fragments, max_depth)
    redacted = redactor.mapping(record, "", 1)
    hits = tuple(sorted(redactor.hits, key=lambda hit: (hit.path, hit.rule)))
    return RedactionResult(record=redacted, hits=hits)


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r} in log line")
        result[key] = value
    return result


def redact_json_line(
    line: str,
    *,
    extra_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Redact one JSON log line holding a single object and return canonical JSON.

    The line must not contain line breaks (strip the terminator first), must be
    a JSON object, and must not repeat keys or use ``NaN``/``Infinity``.
    """
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, not {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("log line is nested too deeply") from exc
    if not isinstance(record, dict):
        raise LogRedactError("log line must hold a JSON object")
    result = redact_record(record, extra_keys=extra_keys, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

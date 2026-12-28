"""Redact secrets from structured JSON log records (variant d28f-208).

``redact_record(record)`` walks a JSON-compatible mapping and returns a
``RedactionResult`` holding a redacted copy plus one ``Redaction`` per field
that changed:

- values under secret-named keys (``password``, ``api_key``, ``Authorization``,
  ``refresh_token``, ...) are replaced wholesale by ``REDACTED``;
- every other string value is scanned for bearer tokens, well-known API key
  shapes, credentials embedded in URLs, ``key=value`` credential pairs and
  email addresses, and only the matched part is replaced.

``redact_json_line`` and ``redact_json_lines`` apply the same logic to
JSON-lines text. Output is fully deterministic: object keys are emitted in
sorted order and redactions are reported in that same traversal order. Only
the Python standard library is used.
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
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_json_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# A key is secret when its compacted (lower-cased, alphanumeric-only) form ends with one of these.
_SECRET_KEY_SUFFIXES = (
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "credentials",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

# (rule, pattern, replacement) applied in order to every string value.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("bearer-token", re.compile(r"\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\g<1>" + REDACTED),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), REDACTED),
    ("github-token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"), REDACTED),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"), REDACTED),
    ("url-credentials", re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(?=@)", re.IGNORECASE), r"\g<1>" + REDACTED),
    (
        "credential-pair",
        re.compile(
            r"(?<![A-Za-z0-9])((?:api[_-]?key|passwd|password|pwd|secret|token)\s*[:=]\s*)"
            r"(?!\[REDACTED\]|Bearer\s)[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        r"\g<1>" + REDACTED,
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), REDACTED),
)

PathPart = str | int


class LogRedactError(ValueError):
    """Raised for malformed log records or invalid redaction options."""


@dataclass(frozen=True)
class Redaction:
    """One redacted field: its location, the rule that fired and how often."""

    path: tuple[PathPart, ...]
    rule: str
    count: int = 1

    @property
    def pointer(self) -> str:
        """The field location as a JSON pointer (RFC 6901), e.g. ``/user/emails/0``."""
        return _pointer(self.path)


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied to it."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_text(text: str) -> tuple[str, tuple[tuple[str, int], ...]]:
    """Redact secret patterns in ``text``.

    Returns the redacted text and ``(rule, count)`` pairs for every rule that
    matched, in rule order.
    """
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    hits: list[tuple[str, int]] = []
    for rule, pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        if count:
            hits.append((rule, count))
    return text, tuple(hits)


def redact_record(
    record: Mapping[str, Any],
    *,
    extra_secret_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> RedactionResult:
    """Return a redacted, key-sorted copy of ``record`` and what was redacted.

    ``extra_secret_keys`` names further keys (compared case- and
    punctuation-insensitively) whose values are always redacted. Nesting
    deeper than ``max_depth`` containers is rejected as malformed.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    extra = _validate_extra_keys(extra_secret_keys)
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise LogRedactError(f"max_depth must be a positive integer, got {max_depth!r}")
    redactions: list[Redaction] = []
    redacted = _redact_mapping(record, (), 1, extra, max_depth, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(
    line: str,
    *,
    extra_secret_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Redact one JSON log record and return it as compact, key-sorted JSON."""
    record = _parse_line(line)
    result = redact_record(record, extra_secret_keys=extra_secret_keys, max_depth=max_depth)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_json_lines(
    text: str,
    *,
    extra_secret_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Redact every record of a JSON-lines document; blank lines are dropped.

    Each output record ends with a newline, so empty input yields ``""``.
    """
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    extra = _validate_extra_keys(extra_secret_keys)
    out: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(redact_json_line(line, extra_secret_keys=extra, max_depth=max_depth) + "\n")
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from exc
    return "".join(out)


def _validate_extra_keys(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, str) or not isinstance(keys, Iterable):
        raise LogRedactError("extra_secret_keys must be an iterable of strings")
    compacted = set()
    for key in keys:
        if not isinstance(key, str):
            raise LogRedactError(f"extra_secret_keys entries must be strings, got {type(key).__name__}")
        compact = _compact(key)
        if not compact:
            raise LogRedactError(f"extra_secret_keys entry {key!r} has no letters or digits")
        compacted.add(compact)
    return frozenset(compacted)


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _is_secret_key(key: str, extra: frozenset[str]) -> bool:
    compact = _compact(key)
    return compact in extra or compact.endswith(_SECRET_KEY_SUFFIXES)


def _parse_line(line: str) -> dict[str, Any]:
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg} at column {exc.colno}") from exc
    if not isinstance(record, dict):
        raise LogRedactError(f"log record must be a JSON object, got {type(record).__name__}")
    return record


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise LogRedactError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite number {name} is not allowed")


def _redact_mapping(
    mapping: Mapping[str, Any],
    path: tuple[PathPart, ...],
    depth: int,
    extra: frozenset[str],
    max_depth: int,
    redactions: list[Redaction],
) -> dict[str, Any]:
    if depth > max_depth:
        raise LogRedactError(f"nesting deeper than {max_depth} at {_describe(path)}")
    for key in mapping:
        if not isinstance(key, str):
            raise LogRedactError(f"keys must be strings, got {type(key).__name__} at {_describe(path)}")
    out: dict[str, Any] = {}
    for key in sorted(mapping):
        child_path = (*path, key)
        value = mapping[key]
        if _is_secret_key(key, extra):
            # Still validate the value so malformed records are rejected consistently.
            _redact_value(value, child_path, depth, extra, max_depth, [])
            out[key] = REDACTED
            redactions.append(Redaction(path=child_path, rule="secret-key"))
        else:
            out[key] = _redact_value(value, child_path, depth, extra, max_depth, redactions)
    return out


def _redact_value(
    value: Any,
    path: tuple[PathPart, ...],
    depth: int,
    extra: frozenset[str],
    max_depth: int,
    redactions: list[Redaction],
) -> Any:
    if isinstance(value, str):
        redacted, hits = redact_text(value)
        redactions.extend(Redaction(path=path, rule=rule, count=count) for rule, count in hits)
        return redacted
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_describe(path)}")
        return value
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, extra, max_depth, redactions)
    if isinstance(value, (list, tuple)):
        if depth + 1 > max_depth:
            raise LogRedactError(f"nesting deeper than {max_depth} at {_describe(path)}")
        return [_redact_value(item, (*path, index), depth + 1, extra, max_depth, redactions) for index, item in enumerate(value)]
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {_describe(path)}")


def _pointer(path: tuple[PathPart, ...]) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in path)


def _describe(path: tuple[PathPart, ...]) -> str:
    return _pointer(path) or "/"

"""Redact secrets from structured JSON log records (variant d28f-168).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted copy plus one ``Redaction`` per
``(path, rule)`` that fired. Two kinds of redaction are applied:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``clientSecret``, ...) are replaced wholesale;
- every other string is scanned for bearer tokens, credentials embedded in
  URLs, ``api_key=...``-style assignments, well-known API key shapes (AWS,
  GitHub, Slack) and email addresses, and only the matched secret is replaced.

``redact_json_line`` and ``redact_log_lines`` apply the same logic to
JSON-lines text. Output objects have sorted keys and redactions are reported
in path order, so results are fully deterministic. Redaction is idempotent:
already-redacted text is left alone. Only the Python standard library is used.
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
    "redact_log_lines",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

SENSITIVE_KEY_RULE = "sensitive-key"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
_SENSITIVE_KEY_FRAGMENTS = (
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

# (rule, pattern) applied in order to every string; the ``value`` group is what gets replaced.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@", re.IGNORECASE)),
    ("bearer-token", re.compile(r"\bbearer\s+(?P<value>[A-Za-z0-9._~+/-]+=*)", re.IGNORECASE)),
    (
        "credential-assignment",
        re.compile(
            r"\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|passwd|password|secret|token)"
            r"[\"']?\s*[:=]\s*[\"']?(?P<value>[^\s\"',;&]+)",
            re.IGNORECASE,
        ),
    ),
    ("aws-access-key-id", re.compile(r"\b(?P<value>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github-token", re.compile(r"\b(?P<value>gh[oprsu]_[A-Za-z0-9]{36,})\b")),
    ("slack-token", re.compile(r"\b(?P<value>xox[abposr]-[A-Za-z0-9-]{10,})\b")),
    ("email", re.compile(r"(?P<value>[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b")),
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class LogRedactError(ValueError):
    """Raised when a log record, log line, or option is invalid."""


@dataclass(frozen=True)
class Redaction:
    """One rule that fired at ``path`` (``$`` is the record root), ``count`` times."""

    path: str
    rule: str
    count: int = 1


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied to it, in path order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def _compact(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _replace_values(pattern: re.Pattern[str], text: str) -> tuple[str, int]:
    """Replace each ``value`` group matched by ``pattern`` with ``REDACTED``."""
    parts: list[str] = []
    position = 0
    hits = 0
    for match in pattern.finditer(text):
        if match.group("value") == REDACTED:
            continue
        start, end = match.span("value")
        parts.append(text[position:start])
        parts.append(REDACTED)
        position = end
        hits += 1
    parts.append(text[position:])
    return "".join(parts), hits


def _redact_string(text: str) -> tuple[str, list[tuple[str, int]]]:
    hits: list[tuple[str, int]] = []
    for rule, pattern in _TEXT_RULES:
        text, count = _replace_values(pattern, text)
        if count:
            hits.append((rule, count))
    return text, hits


def redact_text(text: str) -> str:
    """Return ``text`` with every secret pattern replaced by ``REDACTED``."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    return _redact_string(text)[0]


def _child_path(path: str, key: str) -> str:
    if _IDENTIFIER.match(key):
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _normalize_fragments(extra_keys: Iterable[str]) -> tuple[str, ...]:
    if isinstance(extra_keys, (str, bytes)) or not isinstance(extra_keys, Iterable):
        raise LogRedactError("extra_keys must be an iterable of strings")
    fragments = set(_SENSITIVE_KEY_FRAGMENTS)
    for key in extra_keys:
        if not isinstance(key, str):
            raise LogRedactError(f"extra_keys entries must be strings, got {type(key).__name__}")
        compacted = _compact(key)
        if not compacted:
            raise LogRedactError(f"extra_keys entry {key!r} has no letters or digits")
        fragments.add(compacted)
    return tuple(sorted(fragments))


class _Redactor:
    def __init__(self, fragments: tuple[str, ...], max_depth: int) -> None:
        self.fragments = fragments
        self.max_depth = max_depth
        self.redactions: list[Redaction] = []

    def is_sensitive(self, key: str) -> bool:
        compacted = _compact(key)
        return any(fragment in compacted for fragment in self.fragments)

    def walk(self, value: object, path: str, depth: int) -> Any:
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"{path}: non-finite number {value!r} is not valid JSON")
            return value
        if isinstance(value, str):
            text, hits = _redact_string(value)
            self.redactions.extend(Redaction(path, rule, count) for rule, count in hits)
            return text
        if depth > self.max_depth:
            raise LogRedactError(f"{path}: nesting exceeds max_depth={self.max_depth}")
        if isinstance(value, list):
            return [self.walk(item, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        if isinstance(value, Mapping):
            return self.walk_mapping(value, path, depth)
        raise LogRedactError(f"{path}: unsupported value type {type(value).__name__}")

    def walk_mapping(self, mapping: Mapping[object, object], path: str, depth: int) -> dict[str, Any]:
        keys: list[str] = []
        for key in mapping:
            if not isinstance(key, str):
                raise LogRedactError(f"{path}: object keys must be strings, got {type(key).__name__}")
            keys.append(key)
        result: dict[str, Any] = {}
        for key in sorted(keys):
            child = _child_path(path, key)
            value = mapping[key]
            if self.is_sensitive(key) and value is not None and value != REDACTED:
                # Walk the hidden value only to validate it; its finer-grained hits are superseded.
                mark = len(self.redactions)
                self.walk(value, child, depth + 1)
                del self.redactions[mark:]
                self.redactions.append(Redaction(child, SENSITIVE_KEY_RULE))
                result[key] = REDACTED
            else:
                result[key] = self.walk(value, child, depth + 1)
        return result


def redact_record(
    record: Mapping[str, object],
    *,
    extra_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> RedactionResult:
    """Redact secrets from a JSON-compatible log ``record``.

    ``extra_keys`` adds key-name fragments whose values are always redacted
    (matched case-insensitively, ignoring punctuation). ``max_depth`` bounds
    container nesting, the record itself being depth 1.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise LogRedactError(f"max_depth must be a positive integer, got {max_depth!r}")
    redactor = _Redactor(_normalize_fragments(extra_keys), max_depth)
    redacted = redactor.walk_mapping(record, "$", 1)
    return RedactionResult(record=redacted, redactions=tuple(redactor.redactions))


def _reject_constant(name: str) -> float:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def redact_json_line(
    line: str,
    *,
    extra_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Redact one JSON log line holding an object; return compact JSON with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg} at column {exc.colno}") from None
    except RecursionError:
        raise LogRedactError("malformed JSON: nesting too deep") from None
    if not isinstance(record, dict):
        raise LogRedactError(f"log record must be a JSON object, got {type(record).__name__}")
    result = redact_record(record, extra_keys=extra_keys, max_depth=max_depth)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def redact_log_lines(
    lines: Iterable[str],
    *,
    extra_keys: Iterable[str] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> list[str]:
    """Redact JSON-lines text, skipping blank lines; errors name the 1-based line number."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise LogRedactError("lines must be an iterable of strings")
    fragments = _normalize_fragments(extra_keys)
    output: list[str] = []
    for number, line in enumerate(lines, start=1):
        if isinstance(line, str) and not line.strip():
            continue
        try:
            output.append(redact_json_line(line, extra_keys=fragments, max_depth=max_depth))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return output

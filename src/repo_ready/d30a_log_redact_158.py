"""Redact secrets from structured JSON log records (variant d30a-158).

``redact_record(record)`` walks a JSON-compatible log record and returns a
copy in which:

- the value of every secret-named key (``password``, ``api_key``,
  ``Authorization``, ``session_id``, ...) is replaced by ``REDACTED``;
- inside every other string, bearer tokens, well-known API key shapes,
  ``key=value`` credential assignments, credentials embedded in URLs and email
  addresses are replaced by ``REDACTED``.

``redact_json_line(line)`` does the same for a single serialized log line and
``redact_records(records)`` for a batch. Each result lists what was redacted
by JSON Pointer path and rule name, never by value, and errors never echo
record contents. Object keys are visited in sorted order, so output and
redaction lists are fully deterministic. Redacting already-redacted output
finds nothing new. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "MAX_DEPTH_LIMIT",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 256

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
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
    "sessionid",
    "token",
)

_NOT_REDACTED = r"(?!\[REDACTED\])"

# (rule, pattern, replacement) applied to string values in this order. Earlier
# rules win on overlapping text because later ones skip ``REDACTED`` values.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url-credentials",
        re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)" + _NOT_REDACTED + r"[^\s/@]+(@)", re.IGNORECASE),
        r"\1" + REDACTED + r"\2",
    ),
    (
        # The token must contain a digit or punctuation so prose such as "bearer messenger" is kept.
        "bearer-token",
        re.compile(r"\b(bearer\s+)(?=[A-Za-z0-9._~+/-]*[0-9._~+/-])[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
        r"\1" + REDACTED,
    ),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), REDACTED),
    ("github-token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"), REDACTED),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"), REDACTED),
    ("secret-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), REDACTED),
    (
        "credential-assignment",
        re.compile(
            r"\b([\w-]*(?:password|passwd|secret|token|api[_-]?key)[\"']?\s*[:=]\s*[\"']?)"
            + _NOT_REDACTED
            + r"[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        r"\1" + REDACTED,
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"),
        REDACTED,
    ),
)


class LogRedactError(ValueError):
    """Raised for malformed log records or invalid arguments."""


@dataclass(frozen=True)
class Redaction:
    """One redacted value: its JSON Pointer path and the rule that matched."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied, in visit order."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...]

    @property
    def count(self) -> int:
        return len(self.redactions)

    def to_json(self) -> str:
        """Serialize the redacted record as one compact line with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_text(text: str) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns in ``text``; return it with one rule name per match."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a str, got {type(text).__name__}")
    rules: list[str] = []
    for rule, pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        rules.extend([rule] * count)
    return text, tuple(rules)


def redact_record(record: Mapping[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Validate a JSON-compatible log record and return a redacted copy."""
    _check_max_depth(max_depth)
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    _validate(record, "", 1, max_depth)
    redactions: list[Redaction] = []
    redacted = _redact_value(record, "", redactions)
    assert isinstance(redacted, dict)
    return RedactionResult(redacted, tuple(redactions))


def redact_records(
    records: Sequence[Mapping[str, object]], *, max_depth: int = DEFAULT_MAX_DEPTH
) -> tuple[RedactionResult, ...]:
    """Redact every record of a batch, preserving input order."""
    _check_max_depth(max_depth)
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise LogRedactError(f"records must be a sequence of mappings, got {type(records).__name__}")
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, max_depth=max_depth))
        except LogRedactError as exc:
            raise LogRedactError(f"record {index}: {exc}") from None
    return tuple(results)


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionResult:
    """Parse one JSON log line holding an object and return its redacted record."""
    _check_max_depth(max_depth)
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a str, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    return redact_record(record, max_depth=max_depth)


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise LogRedactError(f"max_depth must be an int, got {type(max_depth).__name__}")
    if not 1 <= max_depth <= MAX_DEPTH_LIMIT:
        raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}, got {max_depth}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise LogRedactError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not allowed")


def _location(path: str) -> str:
    return path or "/"


def _validate(value: object, path: str, depth: int, max_depth: int) -> None:
    if isinstance(value, Mapping):
        if depth > max_depth:
            raise LogRedactError(f"nesting deeper than {max_depth} at {_location(path)}")
        for key, child in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"object keys must be str, got {type(key).__name__} at {_location(path)}")
            _validate(child, f"{path}/{_escape(key)}", depth + 1, max_depth)
    elif isinstance(value, list):
        if depth > max_depth:
            raise LogRedactError(f"nesting deeper than {max_depth} at {_location(path)}")
        for index, child in enumerate(value):
            _validate(child, f"{path}/{index}", depth + 1, max_depth)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_location(path)}")
    elif value is not None and not isinstance(value, (str, int)):
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {_location(path)}")


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: object, path: str, redactions: list[Redaction]) -> object:
    if isinstance(value, str):
        text, rules = redact_text(value)
        redactions.extend(Redaction(path, rule) for rule in rules)
        return text
    if isinstance(value, Mapping):
        out: dict[str, object] = {}
        for key in sorted(value):
            child_path = f"{path}/{_escape(key)}"
            child = value[key]
            if _is_secret_key(key) and child is not None and child != REDACTED:
                out[key] = REDACTED
                redactions.append(Redaction(child_path, "secret-key"))
            else:
                out[key] = _redact_value(child, child_path, redactions)
        return out
    if isinstance(value, list):
        return [_redact_value(child, f"{path}/{index}", redactions) for index, child in enumerate(value)]
    return value

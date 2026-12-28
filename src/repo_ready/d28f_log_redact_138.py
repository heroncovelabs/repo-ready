"""Redact secrets from structured JSON log records (variant d28f-138).

``redact_record`` walks a JSON-compatible log record and returns a redacted
copy plus a report of what was removed:

- values stored under sensitive keys (``password``, ``api_key``,
  ``Authorization``, ...) are replaced wholesale, whatever their type;
- inside every other string, bearer tokens, well-known API key formats,
  ``key=value`` credentials and email addresses are replaced in place.

String scanning is a single left-to-right pass, so a placeholder is never
redacted twice.  Output objects have their keys sorted and redactions are
reported in that same traversal order, so equal inputs always produce equal
results.  Keys themselves are never rewritten.  Input that is not plain JSON
(non-string keys, tuples, non-finite floats, excessive nesting) raises
``RedactionError``; its message names the offending location, never a value.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

JSONValue = Any  # None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]

KINDS = ("key", "bearer", "api_key", "credential", "email")

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorization",
        "clientsecret",
        "cookie",
        "passwd",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "sessionid",
        "setcookie",
        "token",
    }
)

_PATTERN = re.compile(
    r"(?P<bearer_prefix>\b(?i:bearer)\s+)(?P<bearer>[A-Za-z0-9\-._~+/]+=*)"
    r"|(?P<api_key>\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36}\b"
    r"|\bsk-[A-Za-z0-9]{20,}\b)"
    r"|(?P<credential_prefix>\b(?i:password|passwd|pwd|secret|token|api[_-]?key)"
    r"\s*[=:]\s*)(?P<credential>[^\s&,;\"']+)"
    r"|(?P<email>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)"
)


class RedactionError(ValueError):
    """Raised when a record or configuration is not valid for redaction."""


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings.

    ``sensitive_keys`` are matched case-insensitively with ``-`` and ``_``
    ignored, so ``API-Key`` and ``api_key`` both match ``apikey``.
    ``max_depth`` bounds container nesting, the top-level record being depth 1.
    """

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = field(default=DEFAULT_SENSITIVE_KEYS)
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise RedactionError("placeholder must be a non-empty string")
        if not isinstance(self.sensitive_keys, frozenset) or not all(
            isinstance(key, str) and _normalize_key(key) for key in self.sensitive_keys
        ):
            raise RedactionError("sensitive_keys must be a frozenset of non-empty strings")
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or self.max_depth < 1
        ):
            raise RedactionError("max_depth must be an integer >= 1")
        object.__setattr__(
            self,
            "sensitive_keys",
            frozenset(_normalize_key(key) for key in self.sensitive_keys),
        )


@dataclass(frozen=True)
class Redaction:
    """``count`` occurrences of ``kind`` removed at JSON Pointer ``path``."""

    path: str
    kind: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied to it."""

    record: dict[str, JSONValue]
    redactions: tuple[Redaction, ...]

    @property
    def total(self) -> int:
        """Total number of individual values redacted."""
        return sum(r.count for r in self.redactions)


def redact_record(
    record: Mapping[str, JSONValue], config: RedactionConfig | None = None
) -> RedactionResult:
    """Return a redacted, key-sorted copy of ``record``; the input is untouched."""
    if config is None:
        config = RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise RedactionError("config must be a RedactionConfig")
    if not isinstance(record, Mapping):
        raise RedactionError("record must be a JSON object")
    redactions: list[Redaction] = []
    redacted = _walk(record, "", 1, config, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON-encoded log record and return it as compact sorted JSON."""
    if not isinstance(line, str):
        raise RedactionError("line must be a string")
    if not line.strip():
        raise RedactionError("line is empty")
    try:
        record = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise RedactionError(f"line is not valid JSON (column {exc.colno})") from exc
    if not isinstance(record, dict):
        raise RedactionError("record must be a JSON object")
    result = redact_record(record, config)
    return json.dumps(
        result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def redact_text(
    text: str, placeholder: str = DEFAULT_PLACEHOLDER
) -> tuple[str, dict[str, int]]:
    """Redact secret patterns in ``text``; return it with per-kind match counts."""
    if not isinstance(text, str):
        raise RedactionError("text must be a string")
    if not isinstance(placeholder, str) or not placeholder:
        raise RedactionError("placeholder must be a non-empty string")
    counts: dict[str, int] = {}

    def replace(match: re.Match[str]) -> str:
        kind = match.lastgroup
        assert kind is not None
        counts[kind] = counts.get(kind, 0) + 1
        prefix = match.group(f"{kind}_prefix") if kind in ("bearer", "credential") else ""
        return prefix + placeholder

    redacted = _PATTERN.sub(replace, text)
    return redacted, {kind: counts[kind] for kind in KINDS if kind in counts}


def _walk(
    value: JSONValue,
    path: str,
    depth: int,
    config: RedactionConfig,
    redactions: list[Redaction],
) -> JSONValue:
    where = path or "record"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RedactionError(f"{where}: non-finite float is not valid JSON")
        return value
    if isinstance(value, str):
        redacted, counts = redact_text(value, config.placeholder)
        redactions.extend(Redaction(path, kind, n) for kind, n in counts.items())
        return redacted
    if isinstance(value, (list, Mapping)) and depth > config.max_depth:
        raise RedactionError(f"{where}: nesting exceeds max_depth {config.max_depth}")
    if isinstance(value, list):
        return [
            _walk(item, f"{path}/{index}", depth + 1, config, redactions)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise RedactionError(f"{where}: object keys must be strings")
        result: dict[str, JSONValue] = {}
        for key in sorted(value):
            child = f"{path}/{_escape_pointer(key)}"
            if _normalize_key(key) in config.sensitive_keys:
                result[key] = config.placeholder
                redactions.append(Redaction(child, "key", 1))
            else:
                result[key] = _walk(value[key], child, depth + 1, config, redactions)
        return result
    raise RedactionError(f"{where}: unsupported type {type(value).__name__}")


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "").replace("_", "")


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unique_object(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise RedactionError("line contains a duplicate object key")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise RedactionError(f"line contains non-finite number {name}")

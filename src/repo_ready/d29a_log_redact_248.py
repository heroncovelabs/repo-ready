"""Deterministic redaction of secrets in structured JSON log records (variant d29a-248).

Public API:

- ``redact_text(text)`` scrubs bearer and basic authorization values, well-known
  API key and token shapes, credentials embedded in URLs, ``password=``/``api_key:``
  style assignments and e-mail addresses from a string.
- ``redact_record(record, *, max_depth=32)`` walks a JSON-compatible mapping and
  returns a ``RedactionReport`` holding a redacted copy (the input is never
  mutated). Values under secret-named keys are replaced entirely, and every string
  is passed through ``redact_text``. ``paths`` lists the changed locations in
  sorted order.
- ``redact_json_line(line, *, max_depth=32)`` parses one JSON log line and
  returns the redacted record serialised with sorted keys and compact separators.

Only the Python standard library is used and every result is deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "REDACTED",
    "RedactionReport",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a value as secret.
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

_BEARER = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_BASIC = re.compile(r"\b(Basic)\s+[A-Za-z0-9+/]+=*", re.IGNORECASE)
_TOKEN_SHAPES = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
)
_URL_CREDENTIALS = re.compile(r"\b([a-z][a-z0-9+.-]*://[^\s/:@]+:)([^\s/@]+)@", re.IGNORECASE)
_KEY_VALUE = re.compile(
    r"(?<![\w])"
    r"((?:[\w.-]*[_.-])?(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key)"
    r"[\"']?\s*[:=]\s*)"
    r"(?:(\")[^\"]*\"|(')[^']*'|[^\s,;&\"']+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactionReport:
    """Result of ``redact_record``: the redacted copy and the sorted dotted paths changed."""

    record: dict[str, Any]
    paths: tuple[str, ...] = field(default=())


def _kv_replacement(match: re.Match[str]) -> str:
    prefix = match.group(1)
    if match.group(2):
        return f'{prefix}"{REDACTED}"'
    if match.group(3):
        return f"{prefix}'{REDACTED}'"
    return prefix + REDACTED


def redact_text(text: str) -> str:
    """Return ``text`` with every recognised secret replaced by ``[REDACTED]``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    result = _BEARER.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
    result = _BASIC.sub(lambda m: f"{m.group(1)} {REDACTED}", result)
    for shape in _TOKEN_SHAPES:
        result = shape.sub(REDACTED, result)
    result = _URL_CREDENTIALS.sub(lambda m: f"{m.group(1)}{REDACTED}@", result)
    result = _KEY_VALUE.sub(_kv_replacement, result)
    return _EMAIL.sub(REDACTED, result)


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _check_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    return max_depth


def _redact_value(value: object, path: str, depth: int, max_depth: int, changed: list[str]) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path or '<root>'}")
        return value
    if isinstance(value, str):
        redacted = redact_text(value)
        if redacted != value:
            changed.append(path or "<root>")
        return redacted
    if isinstance(value, Mapping | list | tuple) and depth + 1 > max_depth:
        raise ValueError(f"record nested deeper than max_depth={max_depth} at {path or '<root>'}")
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth + 1, max_depth, changed)
    if isinstance(value, list | tuple):
        out: list[Any] = []
        for index, item in enumerate(value):
            out.append(_redact_value(item, f"{path}[{index}]", depth + 1, max_depth, changed))
        return out
    raise TypeError(f"unsupported value type {type(value).__name__} at {path or '<root>'}")


def _redact_mapping(record: Mapping[Any, Any], path: str, depth: int, max_depth: int, changed: list[str]) -> dict[str, Any]:
    # ``depth`` is the 1-based nesting level of ``record``; the root mapping is level 1.
    out: dict[str, Any] = {}
    for key in sorted(record, key=_sort_key):
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}")
        child = f"{path}.{key}" if path else key
        value = record[key]
        if _is_secret_key(key) and value is not None:
            out[key] = REDACTED
            changed.append(child)
        else:
            out[key] = _redact_value(value, child, depth, max_depth, changed)
    return out


def _sort_key(key: object) -> tuple[int, str]:
    # Non-str keys sort first so that _redact_mapping can reject them with a clear TypeError.
    return (1, key) if isinstance(key, str) else (0, type(key).__name__)


def redact_record(record: Mapping[str, object], *, max_depth: int = DEFAULT_MAX_DEPTH) -> RedactionReport:
    """Return a redacted copy of a JSON-compatible ``record`` plus the sorted list of changed paths.

    Raises TypeError for a non-mapping record, non-str keys or unsupported value types,
    and ValueError for non-finite floats or nesting deeper than ``max_depth``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    limit = _check_max_depth(max_depth)
    changed: list[str] = []
    redacted = _redact_mapping(record, "", 1, limit, changed)
    return RedactionReport(record=redacted, paths=tuple(sorted(set(changed))))


def redact_json_line(line: str, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Redact one JSON log line and return it as compact JSON with sorted keys.

    Raises TypeError for a non-str line, ValueError for invalid JSON, a top-level value
    that is not an object, or any error ``redact_record`` raises.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not line.strip():
        raise ValueError("line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON log line: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"JSON log line must be an object, not {type(parsed).__name__}")
    report = redact_record(parsed, max_depth=max_depth)
    return json.dumps(report.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")

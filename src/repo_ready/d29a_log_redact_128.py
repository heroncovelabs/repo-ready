"""Deterministic redaction of secrets in structured JSON log records (variant d29a-128).

Three entry points cover the common cases:

* :func:`redact_text` redacts secrets inside a free-form string.
* :func:`redact_record` redacts a structured record (nested mappings and
  sequences).  Values under sensitive keys (for example ``password`` or
  ``api_key``) are replaced entirely.
* :func:`redact_json_line` takes one JSON log line, redacts it and returns a
  canonical JSON line with sorted keys.

Redacted material is replaced by the fixed placeholders :data:`REDACTED` and
:data:`REDACTED_EMAIL`.  Rules are applied in a fixed order and the output is
a pure function of the input, so identical input always yields identical
output.  Inputs are validated strictly: wrong types, non-finite floats,
oversized text and malformed JSON raise :class:`LogRedactError` (a
``ValueError``) or ``TypeError`` before any work is done.  Only the standard
library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "MAX_TEXT_LENGTH",
    "REDACTED",
    "REDACTED_EMAIL",
    "RedactionResult",
    "RedactionRule",
    "LogRedactError",
    "RULES",
    "SENSITIVE_KEY_PARTS",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_TEXT_LENGTH = 1_000_000
MAX_DEPTH = 32

# Normalised key fragments (lower case, ``-`` replaced by ``_``) whose values are
# always redacted, whatever they contain.
SENSITIVE_KEY_PARTS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
)


class LogRedactError(ValueError):
    """Raised when a log record or text cannot be redacted (invalid input)."""


@dataclass(frozen=True)
class RedactionRule:
    """A named regular-expression rule and its replacement template."""

    name: str
    pattern: re.Pattern[str]
    replacement: str


def _rule(name: str, pattern: str, replacement: str) -> RedactionRule:
    return RedactionRule(name, re.compile(pattern), replacement)


# Order matters: earlier rules run first.  Every rule must be idempotent, so
# placeholders are excluded from the value part of the patterns.
RULES: tuple[RedactionRule, ...] = (
    _rule(
        "bearer_token",
        r"(?i)\b(bearer)\s+(?!\[REDACTED\])[A-Za-z0-9\-._~+/]+=*",
        r"\1 " + REDACTED,
    ),
    _rule(
        "keyed_secret",
        r"(?i)\b((?:x-)?api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
        r"client[_-]?secret|password|passwd|secret|token)"
        r"([\"']?\s*[:=]\s*[\"']?)(?!\[REDACTED\])[^\s\"',;&]+",
        r"\1\2" + REDACTED,
    ),
    _rule(
        "provider_token",
        r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{16,}|"
        r"xox[abpr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{16,})",
        REDACTED,
    ),
    _rule(
        "url_credentials",
        r"(?i)\b([a-z][a-z0-9+.-]*://)(?!\[REDACTED\])[^\s:/@]+:[^\s@/]+@",
        r"\1" + REDACTED + "@",
    ),
    _rule(
        "email",
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
        REDACTED_EMAIL,
    ),
)


@dataclass(frozen=True)
class RedactionResult:
    """Outcome of :func:`redact_record`.

    ``record`` is a new dictionary; the input is never modified.
    ``redaction_count`` is the number of secrets replaced, and
    ``redacted_paths`` is the sorted tuple of dotted paths that changed.
    """

    record: dict[str, Any]
    redaction_count: int
    redacted_paths: tuple[str, ...]


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, credentials and emails redacted."""
    return _redact_text_counted(text)[0]


def _redact_text_counted(text: object) -> tuple[str, int]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if len(text) > MAX_TEXT_LENGTH:
        raise LogRedactError(f"text longer than {MAX_TEXT_LENGTH} characters")
    total = 0
    for rule in RULES:
        text, count = rule.pattern.subn(rule.replacement, text)
        total += count
    return text, total


def _is_sensitive_key(key: str) -> bool:
    normalised = key.lower().replace("-", "_")
    return any(part in normalised for part in SENSITIVE_KEY_PARTS)


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a structured log record and report what was changed.

    Keys must be ``str``.  Values may be ``str``, ``int``, ``bool``, ``None``,
    finite ``float``, or nested ``Mapping``/``list``/``tuple`` containers of
    those.  Anything else raises ``TypeError``; non-finite floats, nesting
    deeper than :data:`MAX_DEPTH` and oversized text raise
    :class:`LogRedactError`.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    paths: set[str] = set()
    total = 0

    def walk(value: Any, path: str, depth: int) -> Any:
        nonlocal total, paths
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path!r}")
        if value is None or isinstance(value, bool | int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite float at {path!r}")
            return value
        if isinstance(value, str):
            new, count = _redact_text_counted(value)
            if count:
                total += count
                paths.add(path)
            return new
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"record keys must be str at {path or '<root>'!r}, not {type(key).__name__}"
                    )
                child = f"{path}.{key}" if path else key
                if _is_sensitive_key(key) and item is not None:
                    # Validate the whole subtree, then replace it; nothing it
                    # contains is reported as a separate redaction.
                    total_before, paths_before = total, set(paths)
                    walk(item, child, depth + 1)
                    total, paths = total_before + 1, paths_before
                    paths.add(child)
                    out[key] = REDACTED
                else:
                    out[key] = walk(item, child, depth + 1)
            return out
        if isinstance(value, list | tuple):
            return [walk(item, f"{path}[{index}]", depth + 1) for index, item in enumerate(value)]
        raise TypeError(f"unsupported value type at {path!r}: {type(value).__name__}")

    walked = walk(record, "", 0)
    return RedactionResult(
        record=walked,
        redaction_count=total,
        redacted_paths=tuple(sorted(paths)),
    )


def redact_json_line(line: str) -> str:
    """Redact one JSON log line and return it as canonical JSON.

    The line must hold a JSON object.  Output uses sorted keys and compact
    separators, so the same record always produces the same line.
    Malformed JSON, non-object JSON and NaN/Infinity raise
    :class:`LogRedactError`; a non-``str`` argument raises ``TypeError``.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if len(line) > MAX_TEXT_LENGTH:
        raise LogRedactError(f"line longer than {MAX_TEXT_LENGTH} characters")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg} at position {exc.pos}") from exc
    except RecursionError as exc:
        raise LogRedactError("JSON nested too deeply") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must be a JSON object, not {type(parsed).__name__}")
    redacted = redact_record(parsed).record
    try:
        return json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"record cannot be serialised: {exc}") from exc


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite JSON constant {name} is not allowed")

"""Redact bearer tokens, API keys and credential patterns from JSON log records.

Public API:

- ``redact_text(text)`` redacts secret-looking substrings of one string.
- ``redact_record(record)`` walks a structured log record (a mapping whose
  values may be strings, numbers, booleans, ``None``, lists and nested
  mappings) and returns a ``RedactionResult`` with a redacted copy plus the
  sorted paths that were changed. Values under secret-named keys
  (``password``, ``api_key``, ``authorization``, ...) are replaced whole.
- ``redact_json_line(line)`` redacts one JSON-encoded log record and returns
  canonical JSON (sorted keys, compact separators), so the output is
  deterministic for equal input.

Invalid arguments raise ``TypeError`` (wrong Python type) or ``LogRedactError``
(a ``ValueError`` subclass for malformed or out-of-range content). Only the
Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32

_KEY_ONLY_SECRETS = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorization",
        "clientsecret",
        "credential",
        "credentials",
        "idtoken",
        "passwd",
        "password",
        "privatekey",
        "pwd",
        "refreshtoken",
        "secret",
        "token",
    }
)

# Patterns are applied in this order; each replacement is idempotent.
_BEARER_RE = re.compile(r"(?i)\b(bearer)[ \t]+[A-Za-z0-9\-._~+/]{8,}=*")
_PREFIXED_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|xox[bpa]-[A-Za-z0-9\-]{8,}|AKIA[0-9A-Z]{16})")
_KEY_VALUE_RE = re.compile(
    r"""(?i)(?<![A-Za-z0-9])
    (api[_-]?key|x[_-]api[_-]key|access[_-]?token|refresh[_-]?token|token|secret|client[_-]?secret|password|passwd|pwd)
    (?![A-Za-z0-9])
    ([ \t]*[=:][ \t]*)
    ("[^"]*"|'[^']*'|[^\s,;&"']+)""",
    re.VERBOSE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or line is malformed or exceeds structural limits."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the sorted paths that were changed."""

    record: dict[str, Any]
    redacted_paths: tuple[str, ...]


def _check_text(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, prefixed API tokens, key/value secrets and emails replaced."""
    _check_text(text, "text")
    out = _BEARER_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
    out = _PREFIXED_TOKEN_RE.sub(REDACTED, out)
    out = _KEY_VALUE_RE.sub(_replace_key_value, out)
    return _EMAIL_RE.sub(REDACTED, out)


def _replace_key_value(match: re.Match[str]) -> str:
    value = match.group(3)
    if value[:1] in ("'", '"'):
        quote = value[0]
        return f"{match.group(1)}{match.group(2)}{quote}{REDACTED}{quote}"
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


def _is_secret_key(key: str) -> bool:
    return re.sub(r"[_\-\s]", "", key).lower() in _KEY_ONLY_SECRETS


def _join_path(parent: str, key: str) -> str:
    return f"{parent}.{key}" if parent else key


class _Walker:
    def __init__(self) -> None:
        self.paths: set[str] = set()

    def value(self, value: object, path: str, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path or '<root>'}")
        if value is None or type(value) is bool or type(value) is int:
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite float at {path or '<root>'}")
            return value
        if type(value) is str:
            cleaned = redact_text(value)
            if cleaned != value:
                self.paths.add(path or "<root>")
            return cleaned
        if isinstance(value, Mapping):
            return self.mapping(value, path, depth + 1)
        if isinstance(value, (list, tuple)):
            return [self.value(item, f"{path}[{i}]", depth + 1) for i, item in enumerate(value)]
        raise TypeError(f"unsupported value type {type(value).__name__} at {path or '<root>'}")

    def mapping(self, value: Mapping[Any, Any], path: str, depth: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in value:
            if type(key) is not str:
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
            child = _join_path(path, key)
            item = value[key]
            if _is_secret_key(key) and item is not None:
                out[key] = REDACTED
                self.paths.add(child)
            else:
                out[key] = self.value(item, child, depth)
        return {key: out[key] for key in sorted(out)}


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted copy of a structured log ``record`` plus the sorted paths it changed."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    walker = _Walker()
    redacted = walker.mapping(record, "", 0)
    return RedactionResult(record=redacted, redacted_paths=tuple(sorted(walker.paths)))


def redact_json_line(line: str) -> str:
    """Redact one JSON-encoded log record and return canonical, deterministic JSON."""
    _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"log line must hold a JSON object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)

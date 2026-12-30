"""Deterministic redaction of secrets in structured JSON log records (variant d30b-108).

Public API:

- ``redact_text(text)`` replaces bearer tokens, well-known API key shapes,
  credentials embedded in URLs, ``key=value`` / ``key: value`` credential
  assignments, and email addresses in a string.
- ``redact_record(record)`` walks a JSON-like mapping. Values under
  credential-named keys (``password``, ``secret``, ``token``, ``api_key``,
  ``authorization``, ...) are replaced wholesale; every other string is passed
  through ``redact_text``. Returns a :class:`RedactionResult`.
- ``redact_json_line(line)`` parses one JSON object log line, redacts it and
  returns it re-serialised with sorted keys and compact separators.

Invalid input raises ``TypeError`` when a value has the wrong type and
:class:`LogRedactionError` (a ``ValueError``) when the value is of the right type
but malformed (bad JSON, duplicate keys, non-finite numbers, cycles, too deep).
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, TypeAlias

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactionError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 64

class LogRedactionError(ValueError):
    """Raised for well-typed but malformed log input."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted JSON-like record and the number of values that were replaced."""

    record: dict[str, object] = field(default_factory=dict)
    redactions: int = 0


# Key names (compacted: lower-cased, non-alphanumerics removed) whose values are always secret.
_SENSITIVE_KEY_FRAGMENTS: Final[tuple[str, ...]] = (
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

_BEARER_RE: Final = re.compile(r"\b(bearer)(\s+)[A-Za-z0-9._~+/-]{8,}=*", re.IGNORECASE)
_TOKEN_SHAPE_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
)
_URL_CREDENTIALS_RE: Final = re.compile(r"\b([a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@", re.IGNORECASE)
_ASSIGNMENT_RE: Final = re.compile(
    r"\b((?:[a-z0-9]+[_-])*(?:api[_-]?key|access[_-]?key|secret|token|password|passwd|credentials?)"
    r"|x-api-key)(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&\"']+)",
    re.IGNORECASE,
)
_EMAIL_RE: Final = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

_Substitution: TypeAlias = Callable[[re.Match[str]], str]


def _sub_counted(pattern: re.Pattern[str], repl: str | _Substitution, text: str) -> tuple[str, int]:
    return pattern.subn(repl, text)


def _assignment_repl(match: re.Match[str]) -> str:
    value = match.group(3)
    if value[0] in "\"'":
        quote = value[0]
        return f"{match.group(1)}{match.group(2)}{quote}{REDACTED}{quote}"
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


def _redact_text_counted(text: str) -> tuple[str, int]:
    """Return the redacted text and how many substitutions were made."""
    total = 0
    text, n = _sub_counted(_BEARER_RE, lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    total += n
    for shape in _TOKEN_SHAPE_RES:
        text, n = _sub_counted(shape, REDACTED, text)
        total += n
    text, n = _sub_counted(_URL_CREDENTIALS_RE, lambda m: f"{m.group(1)}{m.group(2)}:{REDACTED}@", text)
    total += n
    text, n = _sub_counted(_ASSIGNMENT_RE, _assignment_repl, text)
    total += n
    text, n = _sub_counted(_EMAIL_RE, REDACTED, text)
    total += n
    return text, total


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, URL credentials and emails replaced by ``REDACTED``."""
    redacted, _ = _redact_text_counted(_check_str(text, "text"))
    return redacted


def _is_sensitive_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SENSITIVE_KEY_FRAGMENTS)


class _Walker:
    """Validates a JSON-like value and redacts it, counting replacements."""

    def __init__(self) -> None:
        self.redactions = 0
        self._active: set[int] = set()

    def value(self, value: object, depth: int, path: str) -> object:
        if value is None or isinstance(value, bool | int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactionError(f"{path}: non-finite float is not allowed")
            return value
        if isinstance(value, str):
            redacted, n = _redact_text_counted(value)
            self.redactions += n
            return redacted
        if isinstance(value, Mapping):
            return self.mapping(value, depth, path)
        if isinstance(value, list | tuple):
            return self.sequence(value, depth, path)
        raise TypeError(f"{path}: unsupported value type {type(value).__name__}")

    def _enter(self, value: object, depth: int, path: str) -> None:
        if depth >= MAX_DEPTH:
            raise LogRedactionError(f"{path}: nesting deeper than {MAX_DEPTH} levels")
        if id(value) in self._active:
            raise LogRedactionError(f"{path}: circular reference")
        self._active.add(id(value))

    def mapping(self, record: Mapping[object, object], depth: int, path: str) -> dict[str, object]:
        self._enter(record, depth, path)
        out: dict[str, object] = {}
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"{path}: keys must be str, not {type(key).__name__}")
            child_path = f"{path}.{key}" if path else key
            child = self.value(record[key], depth + 1, child_path)
            if _is_sensitive_key(key) and child is not None:
                child = REDACTED
                self.redactions += 1
            out[key] = child
        self._active.discard(id(record))
        return out

    def sequence(self, items: list[object] | tuple[object, ...], depth: int, path: str) -> list[object]:
        self._enter(items, depth, path)
        out = [self.value(item, depth + 1, f"{path}[{index}]") for index, item in enumerate(items)]
        self._active.discard(id(items))
        return out


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Return a redacted copy of a JSON-like mapping with a count of replaced values."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    walker = _Walker()
    out = walker.mapping(record, 0, "")
    return RedactionResult(record=out, redactions=walker.redactions)


def _reject_constant(name: str) -> None:
    raise LogRedactionError(f"non-finite number {name} is not allowed")


def _object_no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise LogRedactionError(f"duplicate key {key!r}")
        out[key] = value
    return out


def redact_json_line(line: str) -> str:
    """Redact one JSON object log line and return it with sorted keys and compact separators."""
    line = _check_str(line, "line")
    try:
        parsed = json.loads(
            line,
            object_pairs_hook=_object_no_duplicates,
            parse_constant=_reject_constant,
        )
    except RecursionError as exc:
        raise LogRedactionError("JSON nesting is too deep") from exc
    except json.JSONDecodeError as exc:
        raise LogRedactionError(f"invalid JSON: {exc.msg} at position {exc.pos}") from exc
    except ValueError as exc:
        # e.g. an integer literal over the interpreter's int-string digit limit
        raise LogRedactionError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactionError(f"log line must be a JSON object, not {type(parsed).__name__}")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

"""Deterministic redaction of bearer tokens, API keys and credentials in logs.

Variant d29a-218 of the ``log_redact`` utility.  Standard library only.

- ``redact_text`` masks secrets inside a single string.
- ``redact_record`` walks a structured (JSON-like) log record, masking string
  values under sensitive keys (``password``, ``token``, ``authorization`` ...)
  and applying the text patterns to every other string, including keys.
- ``redact_json_line`` parses one JSON object line and redacts it.

Redaction is pure: inputs are never mutated.  Output is deterministic: the same
input always yields the same record and the same sorted ``Redaction`` tuple.
Redacted values are replaced by ``[REDACTED]``.  Error messages name the
location (a path such as ``$.headers.authorization``) and the offending type,
never the value itself, so secrets do not leak through exceptions.

Errors: a value of the wrong type raises ``TypeError``.  A well-typed value that
is malformed (bad JSON, non-finite float, cycle, too deep, key collision after
redaction) raises ``LogRedactError``, a ``ValueError`` subclass.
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
    "KIND_API_KEY",
    "KIND_BEARER_TOKEN",
    "KIND_CREDENTIAL",
    "KIND_EMAIL",
    "KIND_SENSITIVE_KEY",
    "KINDS",
    "LogRedactError",
    "Redaction",
    "RedactionResult",
    "TextRedaction",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

KIND_BEARER_TOKEN = "bearer_token"
KIND_API_KEY = "api_key"
KIND_CREDENTIAL = "credential"
KIND_EMAIL = "email"
KIND_SENSITIVE_KEY = "sensitive_key"
KINDS: tuple[str, ...] = (
    KIND_API_KEY,
    KIND_BEARER_TOKEN,
    KIND_CREDENTIAL,
    KIND_EMAIL,
    KIND_SENSITIVE_KEY,
)

# Normalised key fragments (lower case, letters and digits only) whose values
# are always masked when they are scalars or strings.
_SENSITIVE_KEY_FRAGMENTS = (
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_CREDENTIAL_URL = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]+=*")
_KEY_VALUE = re.compile(
    r"(?i)(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|client[_-]?secret"
    r"|secret|passwd|password|token)"
    r"(([\"']?\s*[:=]\s*))"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;&\"']+)"
)
# Vendor key shapes; prefixes are split so the source holds no token-like literal.
_PREFIXED_KEY = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    + "s" + "k-[A-Za-z0-9_-]{16,}"
    + "|" + "AK" + "IA[0-9A-Z]{16}"
    + "|" + "gh" + "p_[A-Za-z0-9]{36,}"
    + "|" + "xo" + "x[abpr]-[A-Za-z0-9-]{10,})"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised for well-typed but malformed log input."""


@dataclass(frozen=True)
class Redaction:
    """One kind of secret masked at one location (``path``)."""

    path: str
    kind: str


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: masked text and the sorted kinds found."""

    text: str
    kinds: tuple[str, ...]


@dataclass(frozen=True)
class RedactionResult:
    """Result of ``redact_record``/``redact_json_line``.

    ``record`` is a new JSON-like structure (dicts and lists only).
    ``redactions`` is sorted by ``(path, kind)`` with no duplicates.
    """

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    def to_json(self) -> str:
        """Serialise ``record`` as compact, key-ordered-as-input JSON."""
        return json.dumps(self.record, ensure_ascii=True, separators=(",", ":"))


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _mask_text(text: str) -> tuple[str, set[str]]:
    found: set[str] = set()

    def sub_count(pattern: re.Pattern[str], repl: Any, kind: str, s: str) -> str:
        new, count = pattern.subn(repl, s)
        if count:
            found.add(kind)
        return new

    out = sub_count(_CREDENTIAL_URL, r"\1\2:" + REDACTED + "@", KIND_CREDENTIAL, text)
    out = sub_count(_BEARER, r"\1 " + REDACTED, KIND_BEARER_TOKEN, out)

    def key_value(match: re.Match[str]) -> str:
        value = match.group(4)
        quote = value[0] if value[:1] in ("'", '"') else ""
        if value[len(quote) : len(value) - len(quote)] == REDACTED:
            return match.group(0)  # already masked: not a new finding
        key = match.group(1).lower()
        found.add(KIND_CREDENTIAL if ("pass" in key or "secret" in key) else KIND_API_KEY)
        return match.group(1) + match.group(2) + quote + REDACTED + quote

    out = _KEY_VALUE.sub(key_value, out)
    out = sub_count(_PREFIXED_KEY, REDACTED, KIND_API_KEY, out)
    out = sub_count(_EMAIL, REDACTED, KIND_EMAIL, out)
    return out, found


def redact_text(text: str) -> TextRedaction:
    """Mask secrets in one string. ``text`` must be ``str``."""
    _check_str(text, "text")
    masked, found = _mask_text(text)
    return TextRedaction(masked, tuple(sorted(found)))


def _is_sensitive_key(key: str) -> bool:
    normalised = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in normalised for fragment in _SENSITIVE_KEY_FRAGMENTS)


def _child_path(parent: str, key: str) -> str:
    return f"{parent}.{key}"


class _Walker:
    def __init__(self) -> None:
        self.found: set[tuple[str, str]] = set()
        self._active: set[int] = set()

    def _note(self, path: str, kinds: set[str]) -> None:
        for kind in kinds:
            self.found.add((path, kind))

    def value(self, value: object, path: str, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"nesting deeper than {MAX_DEPTH} at {path}")
        if value is None or isinstance(value, bool | int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite float at {path}")
            return value
        if isinstance(value, str):
            masked, kinds = _mask_text(value)
            self._note(path, kinds)
            return masked
        if isinstance(value, Mapping):
            return self._mapping(value, path, depth)
        if isinstance(value, list | tuple):
            return self._sequence(value, path, depth)
        raise TypeError(f"unsupported type {type(value).__name__} at {path}")

    def _enter(self, container: object, path: str) -> int:
        ident = id(container)
        if ident in self._active:
            raise LogRedactError(f"cycle detected at {path}")
        self._active.add(ident)
        return ident

    def _mapping(self, value: Mapping[Any, Any], path: str, depth: int) -> dict[str, Any]:
        ident = self._enter(value, path)
        try:
            out: dict[str, Any] = {}
            for raw_key, raw_value in value.items():
                if not isinstance(raw_key, str):
                    raise TypeError(
                        f"record keys must be str, not {type(raw_key).__name__} at {path}"
                    )
                child = _child_path(path, raw_key)
                key, key_kinds = _mask_text(raw_key)
                self._note(child, key_kinds)
                if key in out:
                    raise LogRedactError(f"duplicate key after redaction at {child}")
                out[key] = self._member(raw_key, raw_value, child, depth)
            return out
        finally:
            self._active.discard(ident)

    def _member(self, raw_key: str, raw_value: object, child: str, depth: int) -> Any:
        sensitive = _is_sensitive_key(raw_key)
        if not sensitive or raw_value is None:
            return self.value(raw_value, child, depth + 1)
        if isinstance(raw_value, Mapping | list | tuple):
            return self.value(raw_value, child, depth + 1)
        if isinstance(raw_value, str) and raw_value == "":
            return raw_value
        if isinstance(raw_value, float) and not math.isfinite(raw_value):
            raise LogRedactError(f"non-finite float at {child}")
        if isinstance(raw_value, str | bool | int | float):
            self.found.add((child, KIND_SENSITIVE_KEY))
            return REDACTED
        raise TypeError(f"unsupported type {type(raw_value).__name__} at {child}")

    def _sequence(self, value: list[Any] | tuple[Any, ...], path: str, depth: int) -> list[Any]:
        ident = self._enter(value, path)
        try:
            return [
                self.value(item, f"{path}[{index}]", depth + 1)
                for index, item in enumerate(value)
            ]
        finally:
            self._active.discard(ident)


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a structured log record. ``record`` must be a mapping with str keys."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    walker = _Walker()
    result = walker.value(record, "$", 0)
    redactions = tuple(Redaction(path, kind) for path, kind in sorted(walker.found))
    return RedactionResult(result, redactions)


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object line and redact it. ``line`` must be ``str``."""
    _check_str(line, "line")
    try:
        parsed = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON line: {type(exc).__name__}") from None
    if not isinstance(parsed, dict):
        raise LogRedactError("JSON line must hold an object")
    return redact_record(parsed)

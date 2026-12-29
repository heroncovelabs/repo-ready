"""Deterministic redaction of secrets and personal data in structured log records.

Variant d29a-008. The public API is:

- ``redact_text(text)`` returns ``text`` with bearer tokens, credential
  ``key=value`` / ``"key": "value"`` pairs, well-known token literals and
  email addresses replaced by ``REDACTED``;
- ``redact_record(record)`` applies the same redaction recursively to a
  JSON-like mapping, and additionally replaces the value of any key whose name
  looks like a credential (``api_key``, ``token``, ``password``, ...) entirely;
- ``redact_json_line(line)`` does the same for one JSON object serialized as a
  string and returns canonical JSON (sorted keys, compact separators).

Inputs are validated strictly: wrong types raise ``TypeError``; malformed,
non-finite, too deeply nested or self-referential data raises
``LogRedactError`` (a ``ValueError`` subclass). Only the Python standard
library is used and every result is deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "REDACTED",
    "MAX_DEPTH",
    "LogRedactError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

# Names of redaction categories, in the order they are reported.
_CATEGORIES = ("bearer_token", "credential_value", "email", "sensitive_key", "token_literal")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_BEARER_RE = re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/-]{8,}=*)")
_CREDENTIAL_RE = re.compile(
    r"""(?i)([\w-]*(?:api[_-]?key|access[_-]?key|private[_-]?key|token|secret|passw(?:or)?d|credential)["']?\s*[:=]\s*)"""
    r"""("[^"]*"|'[^']*'|[^\s,;&"'\[\]{}]+)"""
)
# Prefix spellings are split so this source holds no literal token-looking prefix.
_TOKEN_LITERAL_RE = re.compile(
    r"\b(?:"
    + "s" + "k-[A-Za-z0-9_-]{16,}"
    + "|" + "AKIA" + "[0-9A-Z]{16}"
    + "|" + "g" + "h[pousr]_[A-Za-z0-9]{20,}"
    + "|" + "x" + "o" + "x[abprs]-[A-Za-z0-9-]{10,}"
    + ")"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a log record or JSON line is malformed or unsafe to process."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus how many values were redacted per category.

    ``redactions`` is a tuple of ``(category, count)`` pairs for every category
    that matched at least once, sorted by category name.
    """

    record: dict[str, Any]
    redactions: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        """Total number of redacted values."""
        return sum(count for _, count in self.redactions)


class _Tally:
    """Mutable counter of redactions per category."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def add(self, category: str, amount: int = 1) -> None:
        if amount:
            self._counts[category] = self._counts.get(category, 0) + amount

    def freeze(self) -> tuple[tuple[str, int], ...]:
        return tuple((name, self._counts[name]) for name in _CATEGORIES if name in self._counts)


def _redact_text(text: str, tally: _Tally) -> str:
    def bearer(match: re.Match[str]) -> str:
        tally.add("bearer_token")
        return match.group(1) + REDACTED

    def credential(match: re.Match[str]) -> str:
        value = match.group(2)
        if value == REDACTED:
            return match.group(0)
        tally.add("credential_value")
        quote = value[0] if value[0] in "\"'" else ""
        return match.group(1) + quote + REDACTED + quote

    def token(match: re.Match[str]) -> str:
        tally.add("token_literal")
        return REDACTED

    def email(match: re.Match[str]) -> str:
        tally.add("email")
        return REDACTED

    text = _BEARER_RE.sub(bearer, text)
    text = _CREDENTIAL_RE.sub(credential, text)
    text = _TOKEN_LITERAL_RE.sub(token, text)
    return _EMAIL_RE.sub(email, text)


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, credentials, token literals and emails redacted.

    Raises ``TypeError`` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _redact_text(text, _Tally())


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _walk(value: Any, depth: int, active: set[int], tally: _Tally) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite float values are not allowed in log records")
        return value
    if isinstance(value, str):
        return _redact_text(value, tally)
    if isinstance(value, list | tuple | Mapping):
        if depth >= MAX_DEPTH:
            raise LogRedactError(f"log record nested deeper than {MAX_DEPTH} levels")
        if id(value) in active:
            raise LogRedactError("log record contains a reference cycle")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                out: dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise LogRedactError(f"record keys must be str, not {type(key).__name__}")
                    walked = _walk(item, depth + 1, active, tally)
                    if item is not None and _is_secret_key(key):
                        tally.add("sensitive_key")
                        walked = REDACTED
                    out[key] = walked
                return out
            return [_walk(item, depth + 1, active, tally) for item in value]
        finally:
            active.discard(id(value))
    raise TypeError(f"unsupported log value type: {type(value).__name__}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted deep copy of a JSON-like log ``record`` with redaction counts.

    The top level must be a mapping with ``str`` keys. Values may be ``str``,
    ``int``, finite ``float``, ``bool``, ``None``, and lists/tuples/mappings of
    those. A non-``None`` value under a credential-like key is replaced by
    ``REDACTED`` whatever its type.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    tally = _Tally()
    result = _walk(record, 0, set(), tally)
    return RedactionResult(record=result, redactions=tally.freeze())


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-standard JSON constant {name!r} is not allowed")


def redact_json_line(line: str) -> str:
    """Redact one JSON object line and return it as canonical JSON.

    Keys are sorted and separators are compact, so equal records always give
    identical output. Raises ``TypeError`` for a non-``str`` argument and
    ``LogRedactError`` if the line is not a valid JSON object.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON log line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON log line must be an object, not {type(parsed).__name__}")
    redacted = redact_record(parsed).record
    return json.dumps(redacted, sort_keys=True, separators=(",", ":"), allow_nan=False)

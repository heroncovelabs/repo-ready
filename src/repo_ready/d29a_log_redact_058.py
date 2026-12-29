"""Redact secrets from structured JSON log records (variant d29a-058).

Public API:

- ``redact_text(text)`` returns ``text`` with bearer tokens, API keys, token
  shapes, URL passwords, credential assignments and email addresses replaced
  by ``REDACTED``.
- ``redact_record(record)`` walks a JSON-like mapping and returns a
  ``RedactionResult`` holding a redacted copy (the input is never mutated).
  Values under sensitive key names (``password``, ``authorization``,
  ``api_key``, ...) are replaced wholesale.
- ``redact_json_line(line)`` redacts one JSON-encoded log record and returns
  it re-serialised with sorted keys, so the output is byte-for-byte stable.
- ``redact_records(records)`` applies ``redact_record`` to a sequence, keeping
  input order.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (right
type, unusable value such as a non-finite float, excessive nesting, or
malformed JSON). Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "JSONValue",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

JSONValue = Union[None, bool, int, float, str, list, dict]

# Key words (lower-cased) whose values are always secret, and adjacent word pairs
# that form one secret name (``x-api-key``, ``client_secret``).
_SENSITIVE_WORDS = frozenset(
    {
        "apikey",
        "authorization",
        "credential",
        "credentials",
        "passwd",
        "password",
        "secret",
        "secrets",
        "token",
        "tokens",
    }
)
_SENSITIVE_PAIRS = frozenset({"apikey", "accesskey", "privatekey", "clientsecret"})

# Token shapes that are secret wherever they appear: (rule name, pattern).
_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("github-token", re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])")),
    ("slack-token", re.compile(r"(?<![A-Za-z0-9_])xox[abposr]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9_-])")),
    ("api-secret-key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])")),
)
_BEARER = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/-]+=*")
_URL_PASSWORD = re.compile(r"(?P<head>[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+(?=@)")
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(?P<key>[A-Za-z0-9_.-]*(?:api[_-]?key|passwd|password|secret|token|credentials?))"
    r"(?P<sep>[\"']?\s*[:=]\s*[\"']?)"
    r"(?P<value>[^\s\"',;&}]+)"
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the sorted, de-duplicated names of rules that fired."""

    record: dict[str, JSONValue]
    rules: tuple[str, ...]


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _redact_str(text: str) -> tuple[str, set[str]]:
    rules: set[str] = set()
    for rule, pattern in _TOKEN_SHAPES:
        text, count = pattern.subn(REDACTED, text)
        if count:
            rules.add(rule)
    text, count = _BEARER.subn(lambda m: f"{m.group(1)} {REDACTED}", text)
    if count:
        rules.add("bearer-token")
    text, count = _URL_PASSWORD.subn(lambda m: m.group("head") + REDACTED, text)
    if count:
        rules.add("url-credentials")
    text, count = _CREDENTIAL_ASSIGNMENT.subn(
        lambda m: m.group("key") + m.group("sep") + REDACTED, text
    )
    if count:
        rules.add("credential-assignment")
    text, count = _EMAIL.subn(REDACTED, text)
    if count:
        rules.add("email-address")
    return text, rules


def redact_text(text: str) -> str:
    """Return ``text`` with secret-looking substrings replaced by ``REDACTED``."""
    _check_text(text, "text")
    return _redact_str(text)[0]


def _is_sensitive_key(key: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key)
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", spaced)]
    if any(word in _SENSITIVE_WORDS for word in words):
        return True
    return any(a + b in _SENSITIVE_PAIRS for a, b in zip(words, words[1:]))


def _redact_value(value: object, depth: int, rules: set[str]) -> JSONValue:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels (cycle or too deep)")
    if value is None or isinstance(value, bool | int):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("record contains a non-finite float")
        return value
    if isinstance(value, str):
        redacted, found = _redact_str(value)
        rules.update(found)
        return redacted
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1, rules)
    if isinstance(value, list | tuple):
        return [_redact_value(item, depth + 1, rules) for item in value]
    raise TypeError(f"unsupported value type in record: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], depth: int, rules: set[str]) -> dict[str, JSONValue]:
    out: dict[str, JSONValue] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, not {type(key).__name__}")
        if value is not None and _is_sensitive_key(key):
            rules.add("sensitive-key")
            out[key] = REDACTED
        else:
            out[key] = _redact_value(value, depth, rules)
    return out


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Return a redacted copy of a JSON-like log record and the rules applied."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    rules: set[str] = set()
    redacted = _redact_mapping(record, 1, rules)
    return RedactionResult(record=redacted, rules=tuple(sorted(rules)))


def redact_json_line(line: str) -> str:
    """Redact one JSON-encoded log record and return it with sorted keys."""
    _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON log line: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON log line must hold an object")
    result = redact_record(parsed)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_records(records: Sequence[Mapping[str, object]]) -> list[RedactionResult]:
    """Redact each record in order; returns one ``RedactionResult`` per input."""
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise TypeError(f"records must be a sequence of mappings, not {type(records).__name__}")
    return [redact_record(item) for item in records]

"""Redact bearer tokens, API keys and credential patterns from log records.

Variant d30a-058 of the ``log_redact`` utility. The public API is:

- ``redact_text(text)`` scans one string and replaces bearer tokens, token
  shapes (AWS, GitHub, Slack, OpenAI-style keys), credential assignments
  (``password=...``, ``api_key: ...``), URL userinfo and e-mail addresses;
- ``redact_record(record)`` walks a JSON-like mapping, replacing the value of
  every secret-named key and scanning every string value with ``redact_text``;
- ``redact_json_record(line)`` does the same for one JSON object encoded as
  text and returns canonical JSON (sorted keys, compact separators).

Inputs are validated strictly: wrong types raise ``TypeError``, malformed or
non-finite values raise ``ValueError``. Output is deterministic. Only the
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
    "BEARER_RULE",
    "CREDENTIAL_RULE",
    "EMAIL_RULE",
    "EMAIL_REDACTED",
    "MAX_DEPTH",
    "REDACTED",
    "RULE_NAMES",
    "SECRET_KEY_RULE",
    "TOKEN_SHAPE_RULE",
    "URL_CREDENTIAL_RULE",
    "JsonRedaction",
    "RecordRedaction",
    "TextRedaction",
    "redact_json_record",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
EMAIL_REDACTED = "[REDACTED_EMAIL]"
MAX_DEPTH = 64

BEARER_RULE = "bearer-token"
TOKEN_SHAPE_RULE = "token-shape"
CREDENTIAL_RULE = "credential-assignment"
URL_CREDENTIAL_RULE = "url-credentials"
EMAIL_RULE = "email-address"
SECRET_KEY_RULE = "secret-key"
RULE_NAMES = (BEARER_RULE, TOKEN_SHAPE_RULE, CREDENTIAL_RULE, URL_CREDENTIAL_RULE, EMAIL_RULE, SECRET_KEY_RULE)

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a key as secret.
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

_BEARER = re.compile(r"\bBearer[ \t]+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_TOKEN_SHAPES = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
)
_CREDENTIAL = re.compile(
    r"(?i)\b(?P<name>x-api-key|api[_-]?key|apikey|access[_-]?key|access[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|private[_-]?key|passwd|password|pwd|secret|token)"
    r"(?P<sep>[\"']?[ \t]*[:=][ \t]*[\"']?)"
    r"(?P<value>[^\s\"',;&]+)"
)
_URL_CREDENTIALS = re.compile(r"(?P<scheme>\b[A-Za-z][A-Za-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class TextRedaction:
    """Result of ``redact_text``: the redacted text and the sorted, unique rule names that fired."""

    text: str
    rules: tuple[str, ...]


@dataclass(frozen=True)
class JsonRedaction:
    """Result of ``redact_json_record``: canonical redacted JSON text and the sorted, unique rule names."""

    json: str
    rules: tuple[str, ...]


@dataclass(frozen=True)
class RecordRedaction:
    """Result of ``redact_record``: a new record (sorted keys) and the sorted, unique rule names that fired."""

    record: dict[str, Any]
    rules: tuple[str, ...]


def _check_text(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> TextRedaction:
    """Return ``text`` with every secret-looking span replaced, plus the rules that matched."""
    _check_text(text, "text")
    fired: set[str] = set()

    def apply(pattern: re.Pattern[str], replacement: Any, rule: str, current: str) -> str:
        updated, count = pattern.subn(replacement, current)
        if count:
            fired.add(rule)
        return updated

    result = apply(_BEARER, "Bearer " + REDACTED, BEARER_RULE, text)
    for shape in _TOKEN_SHAPES:
        result = apply(shape, REDACTED, TOKEN_SHAPE_RULE, result)
    result = apply(_CREDENTIAL, lambda m: m.group("name") + m.group("sep") + REDACTED, CREDENTIAL_RULE, result)
    result = apply(_URL_CREDENTIALS, lambda m: m.group("scheme") + REDACTED + "@", URL_CREDENTIAL_RULE, result)
    result = apply(_EMAIL, EMAIL_REDACTED, EMAIL_RULE, result)
    return TextRedaction(result, tuple(sorted(fired)))


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _redact_value(value: object, depth: int, fired: set[str]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels")
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("record contains a non-finite float")
        return value
    if type(value) is str:
        redacted = redact_text(value)
        fired.update(redacted.rules)
        return redacted.text
    if isinstance(value, Mapping):
        return _redact_mapping(value, depth + 1, fired)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, depth + 1, fired) for item in value]
    raise TypeError(f"unsupported record value type: {type(value).__name__}")


def _redact_mapping(record: Mapping[object, object], depth: int, fired: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in sorted(_check_key(k) for k in record):
        value = record[key]
        if _is_secret_key(key) and value is not None:
            fired.add(SECRET_KEY_RULE)
            out[key] = REDACTED
        else:
            out[key] = _redact_value(value, depth, fired)
    return out


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"record keys must be str, not {type(key).__name__}")
    return key


def redact_record(record: Mapping[str, object]) -> RecordRedaction:
    """Return a redacted copy of a JSON-like ``record`` with sorted keys and the rules that fired.

    Values of secret-named keys (``password``, ``token``, ``api_key``, ...) become
    ``"[REDACTED]"`` unless they are ``None``. Other strings are scanned with
    ``redact_text``. The input is not modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    fired: set[str] = set()
    out = _redact_mapping(record, 1, fired)
    return RecordRedaction(out, tuple(sorted(fired)))


def _reject_constant(name: str) -> None:
    raise ValueError(f"record contains non-finite constant {name}")


def redact_json_record(line: str) -> JsonRedaction:
    """Parse one JSON object from ``line``, redact it and return its canonical JSON in ``json``.

    The canonical form uses sorted keys, compact separators and ``ensure_ascii=False``.
    Malformed JSON, non-object documents and non-finite numbers raise ``ValueError``.
    """
    _check_text(line, "line")
    try:
        document = json.loads(line, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("record nested too deeply") from exc
    if not isinstance(document, dict):
        raise ValueError("log line must hold a JSON object")
    redacted = redact_record(document)
    canonical = json.dumps(redacted.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return JsonRedaction(canonical, redacted.rules)

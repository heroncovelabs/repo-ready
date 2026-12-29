"""Redact secrets from structured JSON log records (variant d29a-188).

Public API:

- ``redact_text(text)`` returns ``text`` with bearer tokens, key/value secrets
  (``api_key=...``, ``"password": "..."``), well-known API token shapes,
  credentials embedded in URLs, and email addresses replaced by placeholders.
- ``redact_record(record)`` walks a JSON-compatible mapping. Values under
  secret-named keys (``password``, ``token``, ``authorization``, ...) are
  replaced wholesale; every other string value goes through ``redact_text``.
  Returns a ``RedactedRecord`` with the new record and per-category counts.
- ``redact_jsonl(text)`` applies ``redact_record`` to every non-blank line of
  a JSON Lines document and returns a ``RedactedLog``.

Placeholders have the form ``[REDACTED:<category>]``. Redaction is idempotent,
deterministic (input order is preserved, counts are sorted by category name)
and uses only the Python standard library. Invalid input raises ``TypeError``
for wrong types and ``ValueError`` for wrong values (non-finite numbers,
nesting too deep, malformed JSON lines).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CATEGORIES",
    "MAX_DEPTH",
    "RedactedLog",
    "RedactedRecord",
    "redact_jsonl",
    "redact_record",
    "redact_text",
]

MAX_DEPTH = 32
CATEGORIES = ("api_key", "bearer_token", "email", "secret_field", "url_credential", "credential_value")

_PLACEHOLDER_PREFIX = "[REDACTED:"

# Compacted (lower-case, alphanumeric-only) key fragments that mark a value as secret.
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

_URL_CREDENTIAL_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]*://)([^\s/:@]+):([^\s/@]+)@")
_BEARER_RE = re.compile(r"\b(bearer)\s+([A-Za-z0-9._~+/\-]+=*)", re.IGNORECASE)
_KEY_VALUE_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|secret|token)"
    r"(\"?\s*[:=]\s*\"?)([^\s\"',;&}\]]+)",
    re.IGNORECASE,
)
_TOKEN_SHAPE_RE = re.compile(
    r"\b(?:(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|xox[abprs]-[A-Za-z0-9\-]{10,}"
    r"|A[K]IA[0-9A-Z]{16})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def _placeholder(category: str) -> str:
    return f"{_PLACEHOLDER_PREFIX}{category}]"


def _is_placeholder(value: str) -> bool:
    return value.startswith(_PLACEHOLDER_PREFIX)


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted JSON object and the number of redactions per category."""

    record: dict[str, Any]
    counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RedactedLog:
    """A redacted JSON Lines document: text, number of records and counts."""

    text: str
    record_count: int
    counts: tuple[tuple[str, int], ...]


def _finalize_counts(counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple((name, counts[name]) for name in sorted(counts) if counts[name])


def _redact_text(text: str, counts: dict[str, int]) -> str:
    def bump(category: str) -> None:
        counts[category] = counts.get(category, 0) + 1

    def url_repl(m: re.Match[str]) -> str:
        if _is_placeholder(m.group(2)):
            return m.group(0)
        bump("url_credential")
        return f"{m.group(1)}{_placeholder('url_credential')}@"

    def bearer_repl(m: re.Match[str]) -> str:
        if _is_placeholder(m.group(2)):
            return m.group(0)
        bump("bearer_token")
        return f"{m.group(1)} {_placeholder('bearer_token')}"

    def key_value_repl(m: re.Match[str]) -> str:
        if _is_placeholder(m.group(3)):
            return m.group(0)
        name = m.group(1).lower()
        if "key" in name or name.startswith(("access", "auth")):
            category = "api_key"
        else:
            category = "credential_value"
        bump(category)
        return f"{m.group(1)}{m.group(2)}{_placeholder(category)}"

    def token_repl(m: re.Match[str]) -> str:
        bump("api_key")
        return _placeholder("api_key")

    def email_repl(m: re.Match[str]) -> str:
        bump("email")
        return _placeholder("email")

    text = _URL_CREDENTIAL_RE.sub(url_repl, text)
    text = _BEARER_RE.sub(bearer_repl, text)
    text = _KEY_VALUE_RE.sub(key_value_repl, text)
    text = _TOKEN_SHAPE_RE.sub(token_repl, text)
    text = _EMAIL_RE.sub(email_repl, text)
    return text


def redact_text(text: str) -> str:
    """Return ``text`` with secrets and email addresses replaced by placeholders."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _redact_text(text, {})


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _check_scalar(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {path}")
        return
    raise TypeError(f"unsupported value type {type(value).__name__} at {path}")


def _walk(value: Any, path: str, depth: int, secret: bool, counts: dict[str, int]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
            child_secret = secret or _is_secret_key(key)
            out[key] = _walk(item, f"{path}.{key}", depth + 1, child_secret, counts)
        return out
    if isinstance(value, (list, tuple)):
        return [_walk(item, f"{path}[{i}]", depth + 1, secret, counts) for i, item in enumerate(value)]
    _check_scalar(value, path)
    if value is None or isinstance(value, bool):
        return value
    if secret:
        counts["secret_field"] = counts.get("secret_field", 0) + 1
        return _placeholder("secret_field")
    if isinstance(value, str):
        return _redact_text(value, counts)
    return value


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Redact a JSON-compatible log record (a mapping with str keys)."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counts: dict[str, int] = {}
    out = _walk(record, "$", 0, False, counts)
    return RedactedRecord(record=out, counts=_finalize_counts(counts))


def redact_jsonl(text: str) -> RedactedLog:
    """Redact every non-blank line of a JSON Lines document.

    Each non-blank line must hold one JSON object. Blank lines are dropped.
    Raises ``ValueError`` naming the 1-based line number on malformed input.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    def parse_float(literal: str) -> float:
        number = float(literal)
        if not math.isfinite(number):
            raise ValueError(f"non-finite number {literal!r}")
        return number

    def reject_constant(literal: str) -> Any:
        raise ValueError(f"non-finite constant {literal!r} is not allowed")

    counts: dict[str, int] = {}
    lines: list[str] = []
    for number, raw in enumerate(text.split("\n"), start=1):
        if not raw.strip():
            continue
        try:
            parsed = json.loads(raw, parse_float=parse_float, parse_constant=reject_constant)
        except ValueError as exc:
            raise ValueError(f"line {number}: invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"line {number}: record must be a JSON object")
        try:
            redacted = _walk(parsed, "$", 0, False, counts)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"line {number}: {exc}") from exc
        lines.append(json.dumps(redacted, ensure_ascii=False, separators=(",", ":")))
    body = "".join(line + "\n" for line in lines)
    return RedactedLog(text=body, record_count=len(lines), counts=_finalize_counts(counts))

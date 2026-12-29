"""Deterministically redact secrets from structured JSON log records.

Variant d29a-028 of the ``log_redact`` utility. The public API is:

- ``redact_text(text)`` redacts bearer tokens, basic-auth credentials,
  ``key=value`` style API keys / passwords / secrets, well-known token shapes
  (AWS access key ids, GitHub, Slack and ``sk-`` style keys), credentials
  embedded in URLs and email addresses inside one string;
- ``redact_record(record)`` walks a structured log record (nested mappings and
  sequences of JSON-like scalars), redacts every string value and replaces
  values stored under secret-named keys (``password``, ``api_key``,
  ``authorization``, ...) entirely; it returns a ``RedactionResult`` whose
  ``findings`` are sorted by path and category;
- ``redact_json_log_line(line)`` does the same for one JSON object encoded as
  text and returns the redacted JSON text.

Inputs are validated strictly: wrong types raise ``TypeError``; empty or
malformed values that cannot be interpreted (non-finite floats, nesting deeper
than ``MAX_DEPTH``, text that is not a JSON object) raise ``ValueError``.
Only the Python standard library is used and results are deterministic.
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
    "REDACTED_EMAIL",
    "RedactionFinding",
    "RedactionResult",
    "redact_json_log_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 32

# Normalised key fragments (lower-case, without '-', '_', '.', ' ') marking a secret-holding field.
_SECRET_KEY_FRAGMENTS = (
    "apikey",
    "accesstoken",
    "authtoken",
    "authorization",
    "passwd",
    "password",
    "privatekey",
    "secret",
)

# Ordered text rules: (category, pattern, replacement). Order matters: earlier rules run first.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "url_credentials",
        re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/:@]+:[^\s/@]+@"),
        r"\1" + REDACTED + "@",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "Bearer " + REDACTED,
    ),
    (
        "basic_auth",
        re.compile(r"(?i)\bbasic\s+[A-Za-z0-9+/]{8,}={0,2}"),
        "Basic " + REDACTED,
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)(\b[a-z0-9_\-]*(?:api[_\-]?key|access[_\-]?token|auth[_\-]?token|secret|passwd|password)"
            r"[\"']?\s*[:=]\s*)([\"']?)([^\s\"'&,;]+)"
        ),
        r"\1\2" + REDACTED,
    ),
    (
        "api_key",
        re.compile(r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abposr]-[A-Za-z0-9\-]{10,}|sk-[A-Za-z0-9_\-]{16,})\b"),
        REDACTED,
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        REDACTED_EMAIL,
    ),
)


@dataclass(frozen=True, slots=True)
class RedactionFinding:
    """One redaction applied to a record: where it happened and what kind of secret it was."""

    path: str
    category: str


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redacted copy of a log record plus the findings, sorted by ``(path, category)``."""

    record: dict[str, Any]
    findings: tuple[RedactionFinding, ...]


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def _apply_text_rules(text: str) -> tuple[str, list[str]]:
    categories: list[str] = []
    for category, pattern, replacement in _TEXT_RULES:
        text, count = pattern.subn(replacement, text)
        categories.extend([category] * count)
    return text, categories


def redact_text(text: str) -> str:
    """Return ``text`` with every recognised secret or email address replaced by a marker."""
    redacted, _ = _apply_text_rules(_check_text(text, "text"))
    return redacted


def _is_secret_key(key: str) -> bool:
    normalised = re.sub(r"[\-_. ]", "", key.lower())
    return any(fragment in normalised for fragment in _SECRET_KEY_FRAGMENTS)


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite float")
        return
    raise TypeError(f"{path} has unsupported type {type(value).__name__}")


def _walk(value: object, path: str, depth: int, findings: list[RedactionFinding]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"{path} exceeds maximum nesting depth {MAX_DEPTH}")
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"keys under {path} must be str, not {type(key).__name__}")
            child = f"{path}.{key}"
            if _is_secret_key(key) and item is not None and not isinstance(item, (Mapping, list, tuple)):
                _check_scalar(item, child)
                out[key] = REDACTED
                findings.append(RedactionFinding(child, "secret_field"))
            else:
                out[key] = _walk(item, child, depth + 1, findings)
        return out
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for index, item in enumerate(value):
            items.append(_walk(item, f"{path}[{index}]", depth + 1, findings))
        return items
    _check_scalar(value, path)
    if isinstance(value, str):
        redacted, categories = _apply_text_rules(value)
        for category in categories:
            findings.append(RedactionFinding(path, category))
        return redacted
    return value


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted deep copy of a structured log ``record``.

    The record must be a mapping with string keys. Values may be strings,
    booleans, integers, finite floats, ``None``, mappings and lists/tuples of
    these. Findings are sorted by ``(path, category)`` so output is stable.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    findings: list[RedactionFinding] = []
    redacted = _walk(record, "$", 0, findings)
    ordered = tuple(sorted(findings, key=lambda f: (f.path, f.category)))
    return RedactionResult(record=redacted, findings=ordered)


def redact_json_log_line(line: str) -> str:
    """Redact one JSON object encoded as text and return the redacted JSON text.

    Raises ``TypeError`` if ``line`` is not a str, and ``ValueError`` if it is
    not valid JSON or does not encode a JSON object.
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("line must encode a JSON object")
    result = redact_record(parsed)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"))

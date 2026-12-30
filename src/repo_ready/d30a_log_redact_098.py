"""Redact bearer tokens, API keys and credential-like values from JSON log records.

Public API (variant d30a-098):

- ``redact_text(text)`` redacts secrets inside one string and returns the new text.
- ``redact_record(record)`` walks a mapping (a structured log record) and returns a
  ``RedactionResult`` with a redacted copy and the findings that caused redactions.
- ``redact_records(records)`` applies ``redact_record`` to a list/tuple of records.
- ``redact_json_line(line)`` redacts one JSON-encoded log record given as text.

Redaction rules, applied in a fixed order so output is deterministic:

- PEM private key blocks;
- credentials embedded in URLs (``scheme://user:pass@host``);
- ``Bearer <token>`` authorization values;
- well-known API key / token shapes (AWS, GitHub, Slack, ``sk-`` keys);
- ``key=value`` / ``key: value`` pairs whose key names a credential;
- email addresses.

A record field whose *key* names a credential (``password``, ``token``,
``api_key``, ``authorization``, ...) has its scalar value replaced wholesale.

Validation is strict: wrong argument types raise ``TypeError``; values that are
well typed but unacceptable (non-finite floats, too deep nesting, malformed JSON)
raise ``ValueError``. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "RedactionFinding",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

# Compacted (lower-cased, alphanumeric-only) key fragments that name a credential.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "clientsecret",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "pwd",
    "secret",
    "token",
)

_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_URL_CREDENTIALS = re.compile(r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+@", re.IGNORECASE)
_BEARER = re.compile(r"(?P<prefix>\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("api-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])(?P<prefix>(?:api[_-]?key|access[_-]?key|auth[_-]?token|client[_-]?secret|secret|password|passwd|pwd|token)"
    r"[\"']?\s*[:=]\s*[\"']?)(?P<value>[^\s\"',;&}]+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

# (rule name, pattern, replacement) in application order.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], str]], ...] = (
    ("private-key-block", _PRIVATE_KEY_BLOCK, lambda m: REDACTED),
    ("url-credentials", _URL_CREDENTIALS, lambda m: m.group("scheme") + REDACTED + "@"),
    ("bearer-token", _BEARER, lambda m: m.group("prefix") + REDACTED),
    *(
        (name, pattern, lambda m: REDACTED)
        for name, pattern in _TOKEN_SHAPES
    ),
    ("credential-assignment", _CREDENTIAL_ASSIGNMENT, lambda m: m.group("prefix") + REDACTED),
    ("email-address", _EMAIL, lambda m: REDACTED),
)

_SECRET_KEY_RULE = "secret-key-name"


@dataclass(frozen=True)
class RedactionFinding:
    """One redaction: ``path`` is a JSON-path-like location such as ``$.user[0].token``."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus the sorted, de-duplicated findings."""

    record: dict[str, Any]
    findings: tuple[RedactionFinding, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.findings)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _apply_text_rules(text: str, path: str, found: set[tuple[str, str]]) -> str:
    for rule, pattern, replace in _TEXT_RULES:
        text, count = pattern.subn(replace, text)
        if count:
            found.add((path, rule))
    return text


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _child_path(path: str, key: str) -> str:
    return f"{path}.{key}"


def _validate_and_redact(value: object, path: str, depth: int, found: set[tuple[str, str]]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels at {path}")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}")
        return value
    if isinstance(value, str):
        return _apply_text_rules(value, path, found)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"object keys must be str, not {type(key).__name__}, at {path}")
            child = _child_path(path, key)
            if _is_secret_key(key) and isinstance(item, (str, int, float)) and not isinstance(item, bool):
                found.add((child, _SECRET_KEY_RULE))
                out[key] = REDACTED
            else:
                out[key] = _validate_and_redact(item, child, depth + 1, found)
        return out
    if isinstance(value, (list, tuple)):
        return [_validate_and_redact(item, f"{path}[{index}]", depth + 1, found) for index, item in enumerate(value)]
    raise TypeError(f"unsupported JSON value of type {type(value).__name__} at {path}")


def _findings(found: set[tuple[str, str]]) -> tuple[RedactionFinding, ...]:
    return tuple(RedactionFinding(path=path, rule=rule) for path, rule in sorted(found))


def redact_text(text: str) -> str:
    """Return ``text`` with every recognised secret replaced by ``REDACTED``."""
    _check_text(text, "text")
    return _apply_text_rules(text, "$", set())


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact one structured log record (a mapping with string keys).

    The input is not modified. Output keeps insertion order of the input.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    found: set[tuple[str, str]] = set()
    redacted = _validate_and_redact(record, "$", 1, found)
    return RedactionResult(record=redacted, findings=_findings(found))


def redact_records(records: Sequence[Mapping[str, Any]]) -> tuple[RedactionResult, ...]:
    """Redact a list or tuple of records, preserving their order."""
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, not {type(records).__name__}")
    results: list[RedactionResult] = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"records[{index}]: {exc}") from exc
    return tuple(results)


def redact_json_line(line: str) -> str:
    """Redact one JSON-encoded log record and return it as compact JSON text.

    Raises ``ValueError`` for malformed JSON or when the top-level value is not an object.
    """
    _check_text(line, "line")
    try:
        parsed = json.loads(line)
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"log record must be a JSON object, not {type(parsed).__name__}")
    return json.dumps(redact_record(parsed).record, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

"""Redact credentials from structured JSON log records (variant d29a-078).

``redact_record(record)`` takes a JSON-like mapping (a parsed log line) and
returns a new record in which secrets are replaced by ``REDACTED``:

- string values containing bearer tokens, well-known API key shapes (AWS
  access key ids, GitHub, Slack and OpenAI-style keys), private key blocks,
  credentials embedded in URLs, ``key=value`` / ``key: value`` secret
  assignments, and email addresses;
- values stored under credential-named keys (``password``, ``api_key``,
  ``token``, ``authorization``, ...), when the value is a non-empty string.

``redact_text(text)`` applies the string rules to a single string.

Every finding records the JSON-pointer-like path (``$.request.headers[0]``)
and the rule name, sorted by ``(path, rule)``. Redaction is deterministic and
never mutates its input. Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "RedactionFinding",
    "RedactionResult",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32  # deepest container nesting accepted by redact_record

# Compacted (lower-cased, alphanumeric-only) key-name fragments that mark a value as secret.
_SECRET_KEY_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "sessionid",
    "token",
)

# (rule, pattern) applied in order to string values. Each pattern replaces its
# whole match with REDACTED unless it defines a ``value`` group, in which case
# only that group is replaced.
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_BEARER = re.compile(r"(?i)\bBearer\s+(?P<value>(?!\[REDACTED\])[A-Za-z0-9._~+/=-]+)")
_TOKEN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\bA(?:K|S)IA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("openai-style-key", re.compile(r"\b" + "s" + r"k-[A-Za-z0-9_-]{16,}\b")),
)
_URL_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>(?!\[REDACTED\])[^\s/@]+)@", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?i)(?<![\w.-])(?:[\w.-]*?(?:api[_-]?key|access[_-]?key|passwd|password|secret|token|authorization))"
    r"[\"']?\s*[:=]\s*[\"']?(?P<value>(?!\[REDACTED\]|Bearer\s)[^\s\"',;&]+)"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class RedactionFinding:
    """One redaction: where it happened (``path``) and which rule fired (``rule``)."""

    path: str
    rule: str

    def __post_init__(self) -> None:
        _check_str(self.path, "path")
        _check_str(self.rule, "rule")
        if not self.path or not self.rule:
            raise ValueError("path and rule must be non-empty")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record plus the sorted findings that produced it."""

    record: dict[str, Any]
    findings: tuple[RedactionFinding, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.record, dict):
            raise TypeError(f"record must be a dict, not {type(self.record).__name__}")
        if not isinstance(self.findings, tuple):
            raise TypeError(f"findings must be a tuple, not {type(self.findings).__name__}")
        for finding in self.findings:
            if not isinstance(finding, RedactionFinding):
                raise TypeError("findings must contain only RedactionFinding instances")


def _check_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")


def _redact_string(text: str) -> tuple[str, list[str]]:
    """Return ``text`` with string-level secrets replaced, plus the rules that fired."""
    rules: list[str] = []

    def sub(pattern: re.Pattern[str], rule: str, current: str, group: str | None = None) -> str:
        def repl(match: re.Match[str]) -> str:
            rules.append(rule)
            if group is None:
                return REDACTED
            start, end = match.span(group)
            whole_start, whole_end = match.span()
            return current[whole_start:start] + REDACTED + current[end:whole_end]

        return pattern.sub(repl, current)

    result = sub(_PRIVATE_KEY_BLOCK, "private-key", text)
    result = sub(_BEARER, "bearer-token", result, "value")
    for rule, pattern in _TOKEN_SHAPES:
        result = sub(pattern, rule, result)
    result = sub(_URL_CREDENTIALS, "url-credentials", result, "value")
    result = sub(_ASSIGNMENT, "secret-assignment", result, "value")
    result = sub(_EMAIL, "email", result)
    return result, rules


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def redact_text(text: str) -> str:
    """Return ``text`` with bearer tokens, API keys, emails and other secrets replaced.

    Raises TypeError if ``text`` is not a ``str``.
    """
    _check_str(text, "text")
    return _redact_string(text)[0]


def _check_key(key: object, path: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"record keys must be str, not {type(key).__name__} (at {path})")
    return key


def _redact_value(
    value: object,
    path: str,
    findings: list[RedactionFinding],
    stack: tuple[int, ...],
) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float is not a valid log value (at {path})")
        return value
    if isinstance(value, str):
        redacted, rules = _redact_string(value)
        for rule in sorted(set(rules)):
            findings.append(RedactionFinding(path, rule))
        return redacted
    if isinstance(value, Mapping | list | tuple):
        if len(stack) >= MAX_DEPTH:
            raise ValueError(f"record nested deeper than {MAX_DEPTH} levels (at {path})")
        if id(value) in stack:
            raise ValueError(f"record contains a reference cycle (at {path})")
        inner = stack + (id(value),)
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key in value:
                name = _check_key(key, path)
                child_path = f"{path}.{name}"
                child = value[key]
                if _is_secret_key(name) and isinstance(child, str) and child:
                    findings.append(RedactionFinding(child_path, "secret-key"))
                    out[name] = REDACTED
                else:
                    out[name] = _redact_value(child, child_path, findings, inner)
            return out
        return [_redact_value(item, f"{path}[{index}]", findings, inner) for index, item in enumerate(value)]
    raise TypeError(f"unsupported log value type {type(value).__name__} (at {path})")


def redact_record(record: Mapping[str, object]) -> RedactionResult:
    """Return a redacted copy of a structured log ``record``.

    The record must be a mapping with string keys. Values may be ``str``,
    ``bool``, ``int``, finite ``float``, ``None``, or nested mappings and
    lists/tuples of those (tuples come back as lists). Anything else raises
    TypeError; NaN or infinite floats, reference cycles and nesting deeper
    than ``MAX_DEPTH`` raise ValueError. The input is never modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    findings: list[RedactionFinding] = []
    redacted = _redact_value(record, "$", findings, ())
    findings.sort(key=lambda f: (f.path, f.rule))
    return RedactionResult(record=redacted, findings=tuple(findings))

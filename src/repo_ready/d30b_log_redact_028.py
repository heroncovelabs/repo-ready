"""Deterministic redaction of secrets in structured JSON log records.

Public API:

- ``redact_text(text)`` redacts secret-looking substrings of one string and
  returns a ``RedactionResult``;
- ``redact_record(record)`` walks a JSON-like mapping (nested mappings and
  lists included), redacting string values and the values of secret-named
  keys, and returns a ``RedactionResult`` whose ``record`` is a new dict;
- ``redact_json_line(line)`` parses one JSON object, redacts it and returns
  canonical JSON (sorted keys, no extra whitespace).

Redacted spans are replaced by ``REDACTED``. Findings are reported as
``RedactionFinding`` values sorted by ``(path, rule)`` so output is stable.
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "RedactionFinding",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 64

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

# Ordered rules: (rule name, compiled pattern, replacement function or template).
# Each replacement receives the match and returns the replacement text.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], str]], ...] = (
    (
        "url_credentials",
        re.compile(r"(?i)([a-z][a-z0-9+.\-]*://)[^\s/:@]+:[^\s/@]+@"),
        lambda m: m.group(1) + REDACTED + "@",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\b(bearer)[ \t]+([A-Za-z0-9._~+/=\-]+)"),
        lambda m: m.group(1) + " " + REDACTED,
    ),
    (
        "basic_credentials",
        re.compile(r"(?i)\b(basic)[ \t]+([A-Za-z0-9+/]{4,}={0,2})"),
        lambda m: m.group(1) + " " + REDACTED,
    ),
    (
        "provider_api_key",
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            r"AKIA[0-9A-Z]{16}"
            r"|ghp_[A-Za-z0-9]{20,}"
            r"|xoxb-[A-Za-z0-9\-]{10,}"
            r"|sk-[A-Za-z0-9_\-]{16,}"
            r")(?![A-Za-z0-9])"
        ),
        lambda m: REDACTED,
    ),
    (
        "key_value_secret",
        re.compile(
            r"(?i)\b(api[_\-]?key|access[_\-]?token|token|secret|password|passwd)"
            r"(\s*[=:]\s*)([\"']?)([^\s\"',;&]+)"
        ),
        lambda m: m.group(1) + m.group(2) + m.group(3) + REDACTED,
    ),
    (
        "email_address",
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        lambda m: REDACTED,
    ),
)


@dataclass(frozen=True, slots=True)
class RedactionFinding:
    """One redacted location: ``path`` is a dotted/indexed locator, ``rule`` names the rule."""

    path: str
    rule: str
    count: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str):
            raise TypeError("path must be a str")
        if not isinstance(self.rule, str):
            raise TypeError("rule must be a str")
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError("count must be an int")
        if self.count < 1:
            raise ValueError("count must be at least 1")


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redacted output plus the sorted findings that produced it.

    ``text`` is set by ``redact_text``; ``record`` by ``redact_record``.
    """

    text: str | None
    record: dict[str, Any] | None
    findings: tuple[RedactionFinding, ...] = field(default=())

    @property
    def redacted(self) -> bool:
        """True when at least one redaction happened."""
        return bool(self.findings)


def _apply_text_rules(text: str, path: str, findings: dict[tuple[str, str], int]) -> str:
    for rule, pattern, replace in _TEXT_RULES:
        count = 0

        def _sub(match: re.Match[str], _replace: Callable[[re.Match[str]], str] = replace) -> str:
            nonlocal count
            replacement = _replace(match)
            if match.group(0) == replacement:
                return match.group(0)
            count += 1
            return replacement

        text = pattern.sub(_sub, text)
        if count:
            findings[(path, rule)] = findings.get((path, rule), 0) + count
    return text


def _is_secret_key(key: str) -> bool:
    compact = "".join(ch for ch in key.lower() if ch.isalnum())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def redact_text(text: str) -> RedactionResult:
    """Redact secret-looking substrings of ``text``."""
    text = _check_text(text, "text")
    findings: dict[tuple[str, str], int] = {}
    redacted = _apply_text_rules(text, "", findings)
    return RedactionResult(text=redacted, record=None, findings=_sorted_findings(findings))


def _sorted_findings(findings: Mapping[tuple[str, str], int]) -> tuple[RedactionFinding, ...]:
    return tuple(
        RedactionFinding(path=path, rule=rule, count=count)
        for (path, rule), count in sorted(findings.items())
    )


def _walk(value: Any, path: str, depth: int, findings: dict[tuple[str, str], int]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nested deeper than {MAX_DEPTH} levels at {path or '<root>'}")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path or '<root>'}")
        return value
    if isinstance(value, str):
        return _apply_text_rules(value, path, findings)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
        for key in sorted(value):
            child_path = f"{path}.{key}" if path else key
            child = value[key]
            if _is_secret_key(key) and isinstance(child, (str, int, float)) and not isinstance(child, bool):
                if child != REDACTED:
                    findings[(child_path, "secret_key")] = findings.get((child_path, "secret_key"), 0) + 1
                out[key] = REDACTED
            else:
                out[key] = _walk(child, child_path, depth + 1, findings)
        return out
    if isinstance(value, (list, tuple)):
        return [_walk(item, f"{path}[{index}]", depth + 1, findings) for index, item in enumerate(value)]
    raise TypeError(f"unsupported value type at {path or '<root>'}: {type(value).__name__}")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Return a redacted copy of a JSON-like log ``record`` mapping."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    findings: dict[tuple[str, str], int] = {}
    redacted = _walk(record, "", 0, findings)
    return RedactionResult(text=None, record=redacted, findings=_sorted_findings(findings))


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object from ``line``, redact it and return canonical JSON in ``text``."""
    line = _check_text(line, "line")
    if not line.strip():
        raise ValueError("line is empty")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON line must hold an object")
    result = redact_record(parsed)
    canonical = json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return RedactionResult(text=canonical, record=result.record, findings=result.findings)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite constant {name} is not allowed")

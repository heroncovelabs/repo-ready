"""Lint ``.env`` text: duplicate keys, unquoted whitespace and secret-like values.

Lines are ``KEY=value`` with an optional ``export`` prefix; blank lines and
``#`` comment lines are skipped. A value may be wrapped in single or double
quotes (no escape processing), and an unquoted value drops a trailing
`` # comment``. Any other line, or a value with an unterminated quote, is
malformed.

:func:`parse_env` is strict and raises :class:`EnvLintError` on the first
malformed line. :func:`lint_env` never raises for file content; it reports
malformed lines alongside the other findings, ordered by line, then code, then
key. Secret values are never echoed in messages.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

__all__ = [
    "DUPLICATE_KEY",
    "MALFORMED_LINE",
    "SECRET_VALUE",
    "UNQUOTED_WHITESPACE",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "lint_env",
    "parse_env",
]

DUPLICATE_KEY = "duplicate-key"
MALFORMED_LINE = "malformed-line"
SECRET_VALUE = "secret-value"
UNQUOTED_WHITESPACE = "unquoted-whitespace"

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_QUOTED = re.compile(r"""^(?:"([^"]*)"|'([^']*)')(?:\s+#.*)?$""")
_INLINE_COMMENT = re.compile(r"(?:^|\s+)#.*$")
_WHITESPACE = re.compile(r"\s")

# Value shapes of well-known credential formats.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # GitHub token
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),  # Slack token
    re.compile(r"\bsk_live_[A-Za-z0-9]{16,}\b"),  # Stripe live key
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),  # PEM private key
)


class EnvLintError(ValueError):
    """Raised for invalid arguments or, in :func:`parse_env`, malformed lines."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    line: int
    key: str
    value: str
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``key`` is empty for malformed lines."""

    line: int
    code: str
    key: str
    message: str


def _parse_line(number: int, raw: str) -> EnvEntry | str | None:
    """Return the entry, ``None`` for blank/comment lines, or an error message."""
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    match = _ASSIGNMENT.match(line)
    if match is None:
        return "expected KEY=value"
    key, rest = match.groups()
    if rest[:1] in ("'", '"'):
        quoted = _QUOTED.match(rest)
        if quoted is None:
            return f"unterminated or trailing text after {rest[0]} quote for {key}"
        value = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
        return EnvEntry(number, key, value, True)
    return EnvEntry(number, key, _INLINE_COMMENT.sub("", rest).strip(), False)


def _scan(text: str) -> Iterator[EnvEntry | EnvIssue]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    for number, raw in enumerate(text.splitlines(), start=1):
        parsed = _parse_line(number, raw)
        if isinstance(parsed, str):
            yield EnvIssue(number, MALFORMED_LINE, "", parsed)
        elif parsed is not None:
            yield parsed


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return every assignment of ``text`` in file order, keeping duplicates."""
    entries: list[EnvEntry] = []
    for item in _scan(text):
        if isinstance(item, EnvIssue):
            raise EnvLintError(f"line {item.line}: {item.message}")
        entries.append(item)
    return tuple(entries)


def _forbidden_set(forbidden_values: Iterable[str]) -> frozenset[str]:
    if isinstance(forbidden_values, (str, bytes)) or not isinstance(forbidden_values, Iterable):
        raise TypeError("forbidden_values must be an iterable of strings")
    values = tuple(forbidden_values)
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"forbidden value must be str, not {type(value).__name__}")
        if not value:
            raise EnvLintError("forbidden value must be non-empty")
    return frozenset(values)


def _is_secret(value: str, forbidden: frozenset[str]) -> bool:
    return value in forbidden or any(pattern.search(value) for pattern in _SECRET_PATTERNS)


def lint_env(text: str, *, forbidden_values: Iterable[str] = ()) -> tuple[EnvIssue, ...]:
    """Return the findings for ``text`` sorted by line, code and key.

    ``forbidden_values`` are exact values that must never appear, in addition
    to the built-in credential shapes.
    """
    forbidden = _forbidden_set(forbidden_values)
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for item in _scan(text):
        if isinstance(item, EnvIssue):
            issues.append(item)
            continue
        if item.key in first_seen:
            message = f"{item.key} already defined on line {first_seen[item.key]}"
            issues.append(EnvIssue(item.line, DUPLICATE_KEY, item.key, message))
        else:
            first_seen[item.key] = item.line
        if not item.quoted and _WHITESPACE.search(item.value):
            message = f"value of {item.key} contains whitespace and must be quoted"
            issues.append(EnvIssue(item.line, UNQUOTED_WHITESPACE, item.key, message))
        if item.value and _is_secret(item.value, forbidden):
            message = f"value of {item.key} looks like a secret"
            issues.append(EnvIssue(item.line, SECRET_VALUE, item.key, message))
    return tuple(sorted(issues, key=lambda issue: (issue.line, issue.code, issue.key)))

"""Lint dotenv (``.env``) text: duplicate keys, unquoted whitespace and secret-like values.

Variant d28b-032. Lines are ``KEY=value`` with an optional ``export`` prefix;
blank lines and lines starting with ``#`` are skipped. Values may be wrapped in
single or double quotes (double-quoted values may contain backslash escapes),
optionally followed by a `` # comment``. Unquoted values drop a trailing
`` # comment``.

Three kinds of issue are reported:

- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: an unquoted value containing whitespace, including
  leading or trailing whitespace;
- ``secret-value``: a value matching one of the forbidden secret patterns.
  The value itself is never echoed in the message.

Lines that are not valid assignments raise :class:`EnvLintError`. Issues are
sorted by line number, then code, so results are fully deterministic. Only the
Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_FORBIDDEN_PATTERNS",
    "DUPLICATE_KEY",
    "SECRET_VALUE",
    "UNQUOTED_WHITESPACE",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintReport",
    "lint_env",
    "parse_env",
]

DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
SECRET_VALUE = "secret-value"

# Pattern name -> regular expression searched for in every value.
DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\bAKIA[0-9A-Z]{16}\b",
    "github-token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "slack-token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "stripe-live-key": r"\b[rs]k_live_[A-Za-z0-9]{16,}\b",
}

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_DOUBLE_QUOTED = re.compile(r'^"((?:[^"\\]|\\.)*)"\s*(?:#.*)?$')
_SINGLE_QUOTED = re.compile(r"^'([^']*)'\s*(?:#.*)?$")
_INLINE_COMMENT = re.compile(r"\s+#.*$")


class EnvLintError(ValueError):
    """Raised for malformed dotenv text or invalid lint options."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    line: int
    key: str
    value: str
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``line`` is 1-based."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries in file order and issues sorted by ``(line, code)``."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _parse_value(raw: str, number: int) -> tuple[str, bool]:
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        match = (_DOUBLE_QUOTED if stripped[0] == '"' else _SINGLE_QUOTED).match(stripped)
        if match is None:
            raise EnvLintError(f"line {number}: unterminated quote or trailing text after quoted value")
        return match.group(1), True
    return _INLINE_COMMENT.sub("", raw), False


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return the assignments of dotenv ``text`` in file order.

    Unquoted values keep their surrounding whitespace so that it can be linted.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.lstrip()
        if not line.strip() or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise EnvLintError(f"line {number}: expected KEY=value")
        value, quoted = _parse_value(match.group(2), number)
        entries.append(EnvEntry(line=number, key=match.group(1), value=value, quoted=quoted))
    return tuple(entries)


def _compile_patterns(patterns: Mapping[str, str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise TypeError(f"forbidden_patterns must be a mapping, not {type(patterns).__name__}")
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for name in sorted(patterns, key=str):
        regex = patterns[name]
        if not isinstance(name, str) or not name.strip():
            raise EnvLintError(f"forbidden pattern name must be a non-empty str, got {name!r}")
        if not isinstance(regex, str) or not regex:
            raise EnvLintError(f"forbidden pattern {name!r} must be a non-empty regex str")
        try:
            compiled.append((name, re.compile(regex)))
        except re.error as exc:
            raise EnvLintError(f"forbidden pattern {name!r} is not a valid regex: {exc}") from None
    return tuple(compiled)


def lint_env(text: str, *, forbidden_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse and lint dotenv ``text``.

    ``forbidden_patterns`` maps pattern names to regexes and replaces
    :data:`DEFAULT_FORBIDDEN_PATTERNS`; pass an empty mapping to disable the
    secret check.
    """
    patterns = _compile_patterns(DEFAULT_FORBIDDEN_PATTERNS if forbidden_patterns is None else forbidden_patterns)
    entries = parse_env(text)
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_seen:
            message = f"{entry.key} already assigned on line {first_seen[entry.key]}"
            issues.append(EnvIssue(entry.line, DUPLICATE_KEY, entry.key, message))
        else:
            first_seen[entry.key] = entry.line
        if not entry.quoted and any(char.isspace() for char in entry.value):
            message = f"{entry.key} has whitespace in an unquoted value; wrap it in quotes"
            issues.append(EnvIssue(entry.line, UNQUOTED_WHITESPACE, entry.key, message))
        for name, regex in patterns:
            if regex.search(entry.value):
                message = f"{entry.key} value matches forbidden secret pattern {name}"
                issues.append(EnvIssue(entry.line, SECRET_VALUE, entry.key, message))
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return EnvLintReport(entries=entries, issues=tuple(issues))

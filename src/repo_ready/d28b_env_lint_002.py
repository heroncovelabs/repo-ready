"""Parse ``.env`` text and lint it for common mistakes (variant d28b-002).

Supported syntax, one assignment per line:

- blank lines and lines whose first non-blank character is ``#`` are skipped;
- ``KEY=value`` with an optional leading ``export`` keyword, where ``KEY``
  matches ``[A-Za-z_][A-Za-z0-9_]*`` and surrounding whitespace is ignored;
- values may be wrapped in matching single or double quotes; quotes are
  removed and no escape sequences are interpreted.  Whitespace outside the
  quotes is ignored.  Unquoted values have no inline comments: ``#`` is part of
  the value.

``lint_env`` reports three kinds of issue:

- ``duplicate-key``: a key assigned again after its first occurrence;
- ``unquoted-whitespace``: an unquoted value containing any whitespace,
  including leading or trailing whitespace after ``=``;
- ``secret-value``: a value matching one of the forbidden secret patterns.

Lines that cannot be parsed raise ``EnvLintError`` naming only the line
number, and issue messages never include values, so secrets are not leaked.
Issues are sorted by line number, then by position in ``ISSUE_CODES``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

ISSUE_CODES = ("duplicate-key", "unquoted-whitespace", "secret-value")

DEFAULT_SECRET_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
    "slack-token": r"\bxox[aboprs]-[A-Za-z0-9-]{10,}\b",
}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_RE = re.compile(r"export\s+")
_QUOTES = ("'", '"')


class EnvLintError(ValueError):
    """Raised when ``.env`` text or lint options are malformed."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool
    raw_value: str


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``code`` is one of ``ISSUE_CODES``."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries in file order and issues in deterministic order."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(_parse_line(stripped, line, number))
    return tuple(entries)


def lint_env(
    text: str,
    secret_patterns: Mapping[str, str] | None = None,
) -> EnvLintReport:
    """Parse ``text`` and report duplicate keys, unquoted whitespace and secrets.

    ``secret_patterns`` maps a rule name to a regular expression searched in
    every value; it defaults to ``DEFAULT_SECRET_PATTERNS``.  Pass an empty
    mapping to disable secret detection.
    """
    compiled = _compile_patterns(DEFAULT_SECRET_PATTERNS if secret_patterns is None else secret_patterns)
    entries = parse_env(text)
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_seen:
            issues.append(
                EnvIssue(
                    entry.line,
                    "duplicate-key",
                    entry.key,
                    f"{entry.key} is already defined on line {first_seen[entry.key]}",
                )
            )
        else:
            first_seen[entry.key] = entry.line
        if not entry.quoted and any(char.isspace() for char in entry.raw_value):
            issues.append(
                EnvIssue(
                    entry.line,
                    "unquoted-whitespace",
                    entry.key,
                    f"{entry.key} has an unquoted value containing whitespace",
                )
            )
        matched = [name for name, pattern in compiled if pattern.search(entry.value)]
        if matched:
            issues.append(
                EnvIssue(
                    entry.line,
                    "secret-value",
                    entry.key,
                    f"{entry.key} looks like a secret ({', '.join(matched)})",
                )
            )
    issues.sort(key=lambda issue: (issue.line, ISSUE_CODES.index(issue.code)))
    return EnvLintReport(entries, tuple(issues))


def _parse_line(stripped: str, line: str, number: int) -> EnvEntry:
    if "=" not in stripped:
        raise EnvLintError(f"line {number}: expected KEY=value")
    left, _, _ = stripped.partition("=")
    key = _EXPORT_RE.sub("", left.strip(), count=1).strip()
    if not _KEY_RE.fullmatch(key):
        raise EnvLintError(f"line {number}: invalid key")
    raw_value = line.partition("=")[2]
    value = raw_value.strip()
    if value[:1] in _QUOTES:
        quote = value[0]
        if len(value) < 2 or value[-1] != quote or quote in value[1:-1]:
            raise EnvLintError(f"line {number}: unterminated or malformed quoted value")
        return EnvEntry(key, value[1:-1], number, True, raw_value)
    return EnvEntry(key, value, number, False, raw_value)


def _compile_patterns(patterns: Mapping[str, str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise TypeError("secret_patterns must be a mapping of rule name to regex")
    compiled = []
    for name, source in patterns.items():
        if not isinstance(name, str) or not name.strip():
            raise EnvLintError("secret pattern names must be non-empty strings")
        if not isinstance(source, str) or not source:
            raise EnvLintError(f"secret pattern {name!r} must be a non-empty regex string")
        try:
            compiled.append((name, re.compile(source)))
        except re.error as exc:
            raise EnvLintError(f"secret pattern {name!r} is not a valid regex") from exc
    return tuple(sorted(compiled, key=lambda item: item[0]))

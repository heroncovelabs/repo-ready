"""Parse ``.env`` text and lint it for common mistakes (variant d28b-062).

``parse_env`` turns ``.env`` text into ordered ``EnvEntry`` records.  Blank
lines and ``#`` comments are skipped, an optional ``export`` prefix is
accepted, values may be wrapped in matching single or double quotes, and an
unquoted value may be followed by an inline comment introduced by whitespace
and ``#``.

``lint_env`` parses the same text and reports:

- ``duplicate-key``: a key already defined on an earlier line;
- ``unquoted-whitespace``: an unquoted value containing whitespace;
- ``secret-value``: a value matching one of the forbidden secret patterns.

Issues are sorted by line, then by position in ``ISSUE_CODES``, so the same
input always yields an identical report.  Malformed lines raise
``EnvLintError`` whose message names only the line number, never its content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

ISSUE_CODES = ("duplicate-key", "unquoted-whitespace", "secret-value")

SECRET_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "slack-token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_RE = re.compile(r"export\s+")
_UNQUOTED_RE = re.compile(r"(.*?)(?:\s+#.*)?")
_TRAILER_RE = re.compile(r"\s*(?:#.*)?")


class EnvLintError(ValueError):
    """Raised when ``.env`` text or a lint option is malformed."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``message`` never includes the offending value."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries in file order and issues sorted by line, then code."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries in file order."""
    return tuple(entry for entry, _ in _parse(text))


def lint_env(text: str, secret_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse ``.env`` text and report duplicate keys, whitespace and secrets.

    ``secret_patterns`` maps a pattern name to a regular expression; it
    defaults to ``SECRET_PATTERNS`` and an empty mapping disables the check.
    """
    patterns = _compile_patterns(SECRET_PATTERNS if secret_patterns is None else secret_patterns)
    parsed = _parse(text)
    first_seen: dict[str, int] = {}
    issues: list[EnvIssue] = []
    for entry, unquoted_whitespace in parsed:
        if entry.key in first_seen:
            issues.append(
                EnvIssue(
                    entry.line,
                    "duplicate-key",
                    entry.key,
                    f"{entry.key} already defined on line {first_seen[entry.key]}",
                )
            )
        else:
            first_seen[entry.key] = entry.line
        if unquoted_whitespace:
            issues.append(
                EnvIssue(
                    entry.line,
                    "unquoted-whitespace",
                    entry.key,
                    f"{entry.key} has an unquoted value containing whitespace",
                )
            )
        for name, pattern in patterns:
            if pattern.search(entry.value):
                issues.append(
                    EnvIssue(
                        entry.line,
                        "secret-value",
                        entry.key,
                        f"{entry.key} value looks like a {name}",
                    )
                )
    issues.sort(key=lambda issue: (issue.line, ISSUE_CODES.index(issue.code)))
    return EnvLintReport(tuple(entry for entry, _ in parsed), tuple(issues))


def _compile_patterns(patterns: Mapping[str, str]) -> list[tuple[str, re.Pattern[str]]]:
    if not isinstance(patterns, Mapping):
        raise TypeError("secret_patterns must be a mapping of names to regular expressions")
    compiled = []
    for name in sorted(patterns, key=str):
        regex = patterns[name]
        if not isinstance(name, str) or not name:
            raise EnvLintError("secret pattern names must be non-empty strings")
        if not isinstance(regex, str) or not regex:
            raise EnvLintError(f"secret pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(regex)))
        except re.error:
            raise EnvLintError(f"secret pattern {name!r} is not a valid regular expression") from None
    return compiled


def _parse(text: str) -> list[tuple[EnvEntry, bool]]:
    """Return each entry paired with whether its unquoted value has whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    parsed = []
    for number, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.removesuffix("\r").lstrip()
        if not line or line.startswith("#"):
            continue
        export = _EXPORT_RE.match(line)
        if export:
            line = line[export.end() :]
        key, sep, rest = line.partition("=")
        key = key.rstrip()
        if not sep:
            raise EnvLintError(f"line {number}: expected KEY=value")
        if not _KEY_RE.fullmatch(key):
            raise EnvLintError(f"line {number}: invalid key")
        value, quoted, has_whitespace = _parse_value(rest, number)
        parsed.append((EnvEntry(key, value, number, quoted), has_whitespace))
    return parsed


def _parse_value(rest: str, number: int) -> tuple[str, bool, bool]:
    """Return ``(value, quoted, unquoted_whitespace)`` for the text after ``=``."""
    stripped = rest.lstrip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvLintError(f"line {number}: unterminated quoted value")
        if not _TRAILER_RE.fullmatch(stripped[end + 1 :]):
            raise EnvLintError(f"line {number}: unexpected text after quoted value")
        return stripped[1:end], True, False
    match = _UNQUOTED_RE.fullmatch(rest)
    assert match is not None  # the pattern matches any single line
    value = match.group(1)
    has_whitespace = any(char.isspace() for char in value)
    return value.strip(), False, has_whitespace

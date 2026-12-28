"""Lint ``.env`` files (variant d28b-132).

Parses ``KEY=value`` lines and flags duplicate keys, unquoted values that
contain whitespace, values that look like real secrets, and malformed lines.
Results are deterministic: issues are ordered by line, then code, then key.
Messages never echo the offending value, so reports are safe to print.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
FORBIDDEN_VALUE = "forbidden-value"
MALFORMED_LINE = "malformed-line"

DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "slack-token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_PREFIX = "export "


class EnvLintError(ValueError):
    """Raised when an argument or ``.env`` line is invalid."""


@dataclass(frozen=True)
class EnvEntry:
    """A parsed ``KEY=value`` assignment."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """A single lint finding on a 1-based line."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries and lint findings for one ``.env`` document."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _parse_value(raw: str) -> tuple[str, bool]:
    """Return ``(value, quoted)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvLintError("unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvLintError("unexpected text after closing quote")
        return raw[1:end], True
    comment = re.search(r"\s#", raw)
    if comment:
        raw = raw[: comment.start()]
    return raw.strip(), False


def _parse_line(text: str, number: int) -> EnvEntry | None:
    """Parse one line; return ``None`` for blanks and comments."""
    stripped = text.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith(_EXPORT_PREFIX):
        stripped = stripped[len(_EXPORT_PREFIX) :].lstrip()
    key, sep, raw = stripped.partition("=")
    key = key.strip()
    if not sep:
        raise EnvLintError(f"line {number}: expected KEY=value")
    if not _KEY_RE.fullmatch(key):
        raise EnvLintError(f"line {number}: invalid key")
    try:
        value, quoted = _parse_value(raw)
    except EnvLintError as exc:
        raise EnvLintError(f"line {number}: {exc}") from None
    return EnvEntry(key=key, value=value, line=number, quoted=quoted)


def _require_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if "\x00" in text:
        raise EnvLintError("text must not contain NUL characters")
    return text


def _compile_patterns(patterns: Mapping[str, str] | None) -> list[tuple[str, re.Pattern[str]]]:
    if patterns is None:
        patterns = DEFAULT_FORBIDDEN_PATTERNS
    if not isinstance(patterns, Mapping):
        raise TypeError("forbidden_patterns must be a mapping of name to regex")
    if not all(isinstance(name, str) and name.strip() for name in patterns):
        raise EnvLintError("forbidden pattern names must be non-empty strings")
    compiled = []
    for name in sorted(patterns):
        pattern = patterns[name]
        if not isinstance(pattern, str) or not pattern:
            raise EnvLintError(f"forbidden pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(pattern)))
        except re.error as exc:
            raise EnvLintError(f"forbidden pattern {name!r} is invalid: {exc}") from None
    return compiled


def parse_env(text: str) -> list[EnvEntry]:
    """Parse ``.env`` text strictly, raising ``EnvLintError`` on malformed lines."""
    entries = []
    for number, line in enumerate(_require_text(text).splitlines(), start=1):
        entry = _parse_line(line, number)
        if entry is not None:
            entries.append(entry)
    return entries


def lint_env(text: str, *, forbidden_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Lint ``.env`` text, reporting malformed lines as issues instead of raising.

    ``forbidden_patterns`` maps a rule name to a regex; it replaces
    ``DEFAULT_FORBIDDEN_PATTERNS`` when given.
    """
    lines = _require_text(text).splitlines()
    patterns = _compile_patterns(forbidden_patterns)
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}

    for number, line in enumerate(lines, start=1):
        try:
            entry = _parse_line(line, number)
        except EnvLintError as exc:
            issues.append(EnvIssue(number, MALFORMED_LINE, "", str(exc)))
            continue
        if entry is None:
            continue
        entries.append(entry)
        key = entry.key
        if key in first_seen:
            issues.append(EnvIssue(number, DUPLICATE_KEY, key, f"{key} already defined on line {first_seen[key]}"))
        else:
            first_seen[key] = number
        if not entry.quoted and any(ch.isspace() for ch in entry.value):
            issues.append(EnvIssue(number, UNQUOTED_WHITESPACE, key, f"{key} has whitespace in an unquoted value"))
        for name, regex in patterns:
            if regex.search(entry.value):
                issues.append(EnvIssue(number, FORBIDDEN_VALUE, key, f"{key} value matches forbidden pattern {name}"))

    issues.sort(key=lambda issue: (issue.line, issue.code, issue.key, issue.message))
    return EnvLintReport(entries=tuple(entries), issues=tuple(issues))

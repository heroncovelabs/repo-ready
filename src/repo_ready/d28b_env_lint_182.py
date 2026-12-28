"""Lint ``.env`` files for duplicate keys, unquoted whitespace and secrets.

``lint_env`` parses ``KEY=value`` lines (an optional ``export`` prefix,
single- or double-quoted values, and ``#`` comments are understood) and
reports:

- ``malformed``: a line that is not a valid assignment, has an invalid key,
  or has an unterminated quoted value;
- ``duplicate-key``: a key assigned again after an earlier line;
- ``unquoted-whitespace``: an unquoted value containing whitespace;
- ``forbidden-value``: a value matching a secret-like pattern.

Issues are sorted by line number, then code, so the same input always yields
an identical ``EnvLintReport``.  Issue messages never include values, so a
report can be printed without leaking the secrets it flags.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MALFORMED = "malformed"
DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
FORBIDDEN_VALUE = "forbidden-value"

CODES = (MALFORMED, DUPLICATE_KEY, UNQUOTED_WHITESPACE, FORBIDDEN_VALUE)

DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "slack-token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_PREFIX = "export "
_QUOTES = ("'", '"')


class EnvLintError(ValueError):
    """Raised when lint arguments are invalid (not when the input has issues)."""


@dataclass(frozen=True)
class EnvEntry:
    """One parsed assignment; ``value`` has quotes and inline comments removed."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One problem found on a 1-based ``line``; ``key`` is empty if unparsable."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Entries in file order and issues sorted by ``(line, CODES position)``."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def lint_env(
    text: str,
    forbidden_patterns: Mapping[str, str] | None = None,
) -> EnvLintReport:
    """Parse ``.env`` ``text`` and report every issue found.

    ``forbidden_patterns`` maps a pattern name to a regular expression matched
    against each value; it defaults to ``DEFAULT_FORBIDDEN_PATTERNS``.
    """
    if not isinstance(text, str):
        raise EnvLintError("text must be a str")
    patterns = _compile_patterns(
        DEFAULT_FORBIDDEN_PATTERNS if forbidden_patterns is None else forbidden_patterns
    )

    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entry = _parse_line(stripped, number)
        if isinstance(entry, EnvIssue):
            issues.append(entry)
            continue
        entries.append(entry)
        issues.extend(_check_entry(entry, first_seen, patterns))
        first_seen.setdefault(entry.key, number)

    issues.sort(key=lambda issue: (issue.line, CODES.index(issue.code), issue.message))
    return EnvLintReport(tuple(entries), tuple(issues))


def lint_env_file(
    path: str | os.PathLike[str],
    forbidden_patterns: Mapping[str, str] | None = None,
) -> EnvLintReport:
    """Read a UTF-8 ``.env`` file at ``path`` and lint it with ``lint_env``."""
    if not isinstance(path, (str, os.PathLike)):
        raise EnvLintError("path must be a str or os.PathLike")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EnvLintError("path is not a readable UTF-8 file") from exc
    return lint_env(text, forbidden_patterns)


def _compile_patterns(patterns: Mapping[str, str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise EnvLintError("forbidden_patterns must be a mapping of name to regex")
    compiled = []
    for name in sorted(patterns, key=str):
        regex = patterns[name]
        if not isinstance(name, str) or not name:
            raise EnvLintError("forbidden pattern names must be non-empty strings")
        if not isinstance(regex, str) or not regex:
            raise EnvLintError(f"forbidden pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(regex)))
        except re.error as exc:
            raise EnvLintError(f"forbidden pattern {name!r} is not a valid regex") from exc
    return tuple(compiled)


def _parse_line(line: str, number: int) -> EnvEntry | EnvIssue:
    if line.startswith(_EXPORT_PREFIX):
        line = line[len(_EXPORT_PREFIX) :].lstrip()
    key, sep, raw_value = line.partition("=")
    key = key.strip()
    if not sep:
        return EnvIssue(number, MALFORMED, "", "line is not a KEY=value assignment")
    if not _KEY_RE.fullmatch(key):
        return EnvIssue(number, MALFORMED, "", "key is not a valid identifier")

    raw_value = raw_value.strip()
    if raw_value[:1] in _QUOTES:
        quote = raw_value[0]
        end = raw_value.find(quote, 1)
        rest = raw_value[end + 1 :].strip() if end != -1 else ""
        if end == -1 or (rest and not rest.startswith("#")):
            return EnvIssue(number, MALFORMED, key, "quoted value is not properly terminated")
        return EnvEntry(key, raw_value[1:end], number, quoted=True)

    value = re.split(r"\s+#", raw_value, maxsplit=1)[0]
    return EnvEntry(key, value, number, quoted=False)


def _check_entry(
    entry: EnvEntry,
    first_seen: Mapping[str, int],
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
) -> list[EnvIssue]:
    issues = []
    if entry.key in first_seen:
        issues.append(
            EnvIssue(
                entry.line,
                DUPLICATE_KEY,
                entry.key,
                f"key already assigned on line {first_seen[entry.key]}",
            )
        )
    if not entry.quoted and any(char.isspace() for char in entry.value):
        issues.append(
            EnvIssue(entry.line, UNQUOTED_WHITESPACE, entry.key, "unquoted value contains whitespace")
        )
    for name, pattern in patterns:
        if pattern.search(entry.value):
            issues.append(
                EnvIssue(
                    entry.line,
                    FORBIDDEN_VALUE,
                    entry.key,
                    f"value matches forbidden pattern {name!r}",
                )
            )
    return issues

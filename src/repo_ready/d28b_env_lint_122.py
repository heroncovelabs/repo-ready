"""Lint ``.env`` files (variant d28b-122).

Lines are ``KEY=value`` with an optional ``export`` prefix; blank lines and
lines starting with ``#`` are ignored. Keys must match
``[A-Za-z_][A-Za-z0-9_]*`` and be followed directly by ``=``. A value may be
wrapped in single or double quotes (no escape sequences); anything after the
closing quote other than whitespace and a ``# comment`` is malformed. Unquoted
values drop a trailing `` # comment``.

Three issues are reported:

- ``duplicate-key``: a key assigned again after its first definition;
- ``unquoted-whitespace``: an unquoted value containing whitespace;
- ``forbidden-value``: a value that looks like a real secret. Only the key and
  the name of the matching rule are reported; values are never echoed.

Malformed lines raise :class:`EnvLintError` naming the line number only.
Issues are ordered by line, then code. Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

__all__ = [
    "DEFAULT_SECRET_PATTERNS",
    "DUPLICATE_KEY",
    "FORBIDDEN_VALUE",
    "UNQUOTED_WHITESPACE",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintReport",
    "lint_env",
    "lint_env_file",
    "parse_env",
]

DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
FORBIDDEN_VALUE = "forbidden-value"

DEFAULT_SECRET_PATTERNS: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "github-token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
        "slack-token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
        "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    }
)

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_INLINE_COMMENT = re.compile(r"\s+#.*$")
_AFTER_QUOTE = re.compile(r"^\s*(?:#.*)?$")


class EnvLintError(ValueError):
    """Raised for invalid arguments or malformed ``.env`` content."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    line: int
    key: str
    value: str
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """A lint finding; ``line`` is 1-based."""

    line: int
    key: str
    code: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _parse_value(raw: str, line: int) -> tuple[str, bool]:
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise EnvLintError(f"line {line}: unterminated quoted value")
        if not _AFTER_QUOTE.match(raw[end + 1 :]):
            raise EnvLintError(f"line {line}: unexpected text after closing quote")
        return raw[1:end], True
    if raw.startswith("#"):
        return "", False
    return _INLINE_COMMENT.sub("", raw), False


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` content into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise EnvLintError(f"line {number}: expected KEY=value")
        value, quoted = _parse_value(match.group(2), number)
        entries.append(EnvEntry(number, match.group(1), value, quoted))
    return tuple(entries)


def _validate_patterns(patterns: Mapping[str, re.Pattern[str]]) -> None:
    if not isinstance(patterns, Mapping):
        raise TypeError("secret_patterns must be a mapping of name to compiled pattern")
    for name, pattern in patterns.items():
        if not isinstance(name, str) or not name:
            raise EnvLintError("secret pattern names must be non-empty strings")
        if not isinstance(pattern, re.Pattern) or not isinstance(pattern.pattern, str):
            raise EnvLintError(f"secret pattern {name!r} must be a compiled str pattern")


def lint_env(
    text: str,
    *,
    secret_patterns: Mapping[str, re.Pattern[str]] = DEFAULT_SECRET_PATTERNS,
) -> EnvLintReport:
    """Parse ``text`` and report duplicate keys, unquoted whitespace and secrets."""
    _validate_patterns(secret_patterns)
    entries = parse_env(text)
    first_seen: dict[str, int] = {}
    issues: list[EnvIssue] = []
    for entry in entries:
        if entry.key in first_seen:
            issues.append(
                EnvIssue(
                    entry.line,
                    entry.key,
                    DUPLICATE_KEY,
                    f"duplicate key {entry.key} (first defined on line {first_seen[entry.key]})",
                )
            )
        else:
            first_seen[entry.key] = entry.line
        if not entry.quoted and any(char.isspace() for char in entry.value):
            issues.append(
                EnvIssue(
                    entry.line,
                    entry.key,
                    UNQUOTED_WHITESPACE,
                    f"value of {entry.key} contains whitespace and must be quoted",
                )
            )
        for name in sorted(secret_patterns):
            if secret_patterns[name].search(entry.value):
                issues.append(
                    EnvIssue(
                        entry.line,
                        entry.key,
                        FORBIDDEN_VALUE,
                        f"value of {entry.key} looks like a secret ({name})",
                    )
                )
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return EnvLintReport(entries, tuple(issues))


def lint_env_file(
    path: Path,
    *,
    secret_patterns: Mapping[str, re.Pattern[str]] = DEFAULT_SECRET_PATTERNS,
) -> EnvLintReport:
    """Read ``path`` as UTF-8 and lint it with :func:`lint_env`."""
    if not isinstance(path, Path):
        raise TypeError(f"path must be a pathlib.Path, not {type(path).__name__}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EnvLintError(f"{path} is not a readable UTF-8 file") from exc
    return lint_env(text, secret_patterns=secret_patterns)

"""Lint dotenv text for duplicate keys, unquoted whitespace and secret-like values (variant d28b-072).

Each non-blank, non-comment line must be ``KEY=value`` with an optional
``export`` prefix. Keys match ``[A-Za-z_][A-Za-z0-9_]*``; whitespace around
``=`` is ignored. A value is either wrapped in matching single or double quotes
(no escapes, the next matching quote closes it, only a ``# comment`` may follow)
or unquoted, in which case a ``#`` preceded by whitespace starts a comment.
Lines that do not follow this grammar raise :class:`EnvLintError`.

Three kinds of issue are reported:

- ``duplicate-key``: a key assigned again after its first line;
- ``unquoted-whitespace``: an unquoted value containing whitespace;
- ``forbidden-secret``: a value matching a secret-like pattern. Only the key
  and pattern name are reported; values are never echoed.

Only the Python standard library is used and results are fully deterministic:
issues are ordered by line, then code, then pattern name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = [
    "DUPLICATE_KEY",
    "FORBIDDEN_SECRET",
    "SECRET_PATTERNS",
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
FORBIDDEN_SECRET = "forbidden-secret"

SECRET_PATTERNS: Mapping[str, re.Pattern[str]] = MappingProxyType(
    {
        "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "github-token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
        "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "slack-token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
        "url-credentials": re.compile(r"://[^/\s:@]+:[^/\s@]+@"),
    }
)

_BOM = chr(0xFEFF)
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_EXPORT = re.compile(r"export\s+")
_INLINE_COMMENT = re.compile(r"\s+#.*\Z")
_PATTERN_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")


class EnvLintError(ValueError):
    """Raised for malformed dotenv text or invalid lint options."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    line: int
    key: str
    value: str = field(repr=False)
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """A lint finding. ``pattern`` names the matched secret pattern for ``forbidden-secret``."""

    line: int
    key: str
    code: str
    message: str
    pattern: str = ""


@dataclass(frozen=True)
class EnvLintReport:
    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _parse_line(number: int, raw: str) -> EnvEntry | None:
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    export = _EXPORT.match(line)
    if export:
        line = line[export.end() :]
    key, sep, rest = line.partition("=")
    key = key.strip()
    if not sep:
        raise EnvLintError(f"line {number}: expected KEY=value")
    if not _KEY.match(key):
        raise EnvLintError(f"line {number}: invalid key {key!r}")
    value = rest.lstrip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end == -1:
            raise EnvLintError(f"line {number}: unterminated {quote} quote")
        trailer = value[end + 1 :].strip()
        if trailer and not trailer.startswith("#"):
            raise EnvLintError(f"line {number}: unexpected text after closing quote")
        return EnvEntry(number, key, value[1:end], quoted=True)
    return EnvEntry(number, key, _INLINE_COMMENT.sub("", rest).strip(), quoted=False)


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return every assignment of a dotenv ``text`` in file order, duplicates included."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    text = text.removeprefix(_BOM)
    entries = (_parse_line(number, raw) for number, raw in enumerate(text.splitlines(), start=1))
    return tuple(entry for entry in entries if entry is not None)


def _secret_patterns(extra_patterns: Mapping[str, str] | None) -> dict[str, re.Pattern[str]]:
    patterns = dict(SECRET_PATTERNS)
    if extra_patterns is None:
        return patterns
    if not isinstance(extra_patterns, Mapping):
        raise TypeError(f"extra_patterns must be a mapping, not {type(extra_patterns).__name__}")
    for name, source in extra_patterns.items():
        if not isinstance(name, str) or not _PATTERN_NAME.match(name):
            raise EnvLintError(f"invalid pattern name {name!r}")
        if name in patterns:
            raise EnvLintError(f"pattern name {name!r} is already defined")
        if not isinstance(source, str):
            raise EnvLintError(f"pattern {name!r} must be a regex string")
        try:
            compiled = re.compile(source)
        except re.error as exc:
            raise EnvLintError(f"pattern {name!r} is not a valid regex: {exc}") from None
        if compiled.search(""):
            raise EnvLintError(f"pattern {name!r} must not match the empty string")
        patterns[name] = compiled
    return patterns


def lint_env(text: str, *, extra_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse and lint dotenv ``text``; ``extra_patterns`` maps new pattern names to regexes."""
    patterns = _secret_patterns(extra_patterns)
    entries = parse_env(text)
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_seen:
            message = f"{entry.key} is already defined on line {first_seen[entry.key]}"
            issues.append(EnvIssue(entry.line, entry.key, DUPLICATE_KEY, message))
        else:
            first_seen[entry.key] = entry.line
        if not entry.quoted and any(char.isspace() for char in entry.value):
            message = f"{entry.key} has an unquoted value containing whitespace"
            issues.append(EnvIssue(entry.line, entry.key, UNQUOTED_WHITESPACE, message))
        for name, pattern in patterns.items():
            if pattern.search(entry.value):
                message = f"{entry.key} holds a value matching the {name} pattern"
                issues.append(EnvIssue(entry.line, entry.key, FORBIDDEN_SECRET, message, name))
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.pattern))
    return EnvLintReport(entries, tuple(issues))

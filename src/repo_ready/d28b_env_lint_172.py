"""Parse and lint dotenv (``.env``) text (variant d28b-172).

Each non-blank, non-comment line must be ``KEY=value`` with an optional
``export`` prefix. Keys match ``[A-Za-z_][A-Za-z0-9_]*``. Values are either:

- single-quoted (``'...'``, no escapes),
- double-quoted (``"..."``, where ``\\"`` and ``\\\\`` may appear; the value is
  kept verbatim and escapes are not expanded), or
- unquoted, where a ``#`` preceded by whitespace starts an inline comment.

A quoted value may only be followed by whitespace and an optional comment.
Lines that do not follow this grammar raise :class:`EnvLintError`.

Three checks are made, each reported as an :class:`EnvIssue`:

- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: an unquoted value containing any whitespace;
- ``secret-value``: a value matching one of the forbidden secret patterns.
  Only the pattern name is reported; the value itself is never echoed.

Issues are ordered by line number, then code, then message, so results are
fully deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_SECRET_PATTERNS",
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

# Pattern name -> regular expression searched for in each value.
DEFAULT_SECRET_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
    "private-key": r"-{5}BEGIN (?:[A-Z]+ )*PRIVATE KEY-{5}",
    "slack-token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}",
    "stripe-live-key": r"\b[rs]k_live_[A-Za-z0-9]{16,}\b",
}

_BOM = chr(0xFEFF)
_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_SINGLE_QUOTED = re.compile(r"\s*'([^']*)'\s*(?:#.*)?")
_DOUBLE_QUOTED = re.compile(r'\s*"((?:[^"\\]|\\.)*)"\s*(?:#.*)?')
_INLINE_COMMENT = re.compile(r"(?:^|\s+)#.*$")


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
    """A lint finding on ``line`` (1-based) for ``key``."""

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


def _parse_value(raw: str, line: int) -> tuple[str, bool]:
    stripped = raw.lstrip()
    if stripped[:1] in ("'", '"'):
        pattern = _SINGLE_QUOTED if stripped[0] == "'" else _DOUBLE_QUOTED
        match = pattern.fullmatch(raw)
        if match is None:
            raise EnvLintError(f"line {line}: unterminated or malformed quoted value")
        return match.group(1), True
    return _INLINE_COMMENT.sub("", raw), False


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return the assignments of dotenv ``text`` in file order.

    Raises ``TypeError`` if ``text`` is not a string and :class:`EnvLintError`
    on the first malformed line.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        line = raw.lstrip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(line)
        if match is None:
            raise EnvLintError(f"line {number}: expected KEY=value")
        value, quoted = _parse_value(match.group(2), number)
        entries.append(EnvEntry(line=number, key=match.group(1), value=value, quoted=quoted))
    return tuple(entries)


def _compile_patterns(patterns: Mapping[str, str]) -> list[tuple[str, re.Pattern[str]]]:
    if not isinstance(patterns, Mapping):
        raise EnvLintError("secret_patterns must be a mapping of name to regex")
    if not all(isinstance(name, str) and name.strip() for name in patterns):
        raise EnvLintError("secret pattern names must be non-empty strings")
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for name in sorted(patterns):
        regex = patterns[name]
        if not isinstance(regex, str) or not regex:
            raise EnvLintError(f"secret pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(regex)))
        except re.error as exc:
            raise EnvLintError(f"secret pattern {name!r} is not a valid regex: {exc}") from exc
    return compiled


def lint_env(text: str, *, secret_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse dotenv ``text`` and report duplicate keys, unquoted whitespace and secrets.

    ``secret_patterns`` maps pattern names to regexes and replaces
    :data:`DEFAULT_SECRET_PATTERNS` when given; an empty mapping disables the
    secret check.
    """
    entries = parse_env(text)
    patterns = _compile_patterns(DEFAULT_SECRET_PATTERNS if secret_patterns is None else secret_patterns)
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_seen:
            message = f"{entry.key} already assigned on line {first_seen[entry.key]}"
            issues.append(EnvIssue(entry.line, DUPLICATE_KEY, entry.key, message))
        else:
            first_seen[entry.key] = entry.line
        if not entry.quoted and any(char.isspace() for char in entry.value):
            message = f"{entry.key} has an unquoted value containing whitespace"
            issues.append(EnvIssue(entry.line, UNQUOTED_WHITESPACE, entry.key, message))
        for name, regex in patterns:
            if regex.search(entry.value):
                message = f"{entry.key} value matches forbidden secret pattern {name!r}"
                issues.append(EnvIssue(entry.line, SECRET_VALUE, entry.key, message))
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return EnvLintReport(entries=entries, issues=tuple(issues))

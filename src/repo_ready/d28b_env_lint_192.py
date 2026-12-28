"""Parse and lint ``.env`` files (variant d28b-192).

``parse_env(text)`` turns ``.env`` text into ordered ``EnvEntry`` records and
raises ``EnvLintError`` on malformed lines. ``lint_env(text)`` parses the text
and reports:

- ``duplicate-key``: a key assigned more than once (every repeat is flagged);
- ``unquoted-whitespace``: an unquoted value containing whitespace, which
  loaders disagree on how to handle;
- ``secret-value``: a value matching a forbidden secret-like pattern (AWS
  access key ids, GitHub and Slack tokens, private key headers by default).

Supported syntax: blank lines, full-line ``#`` comments, an optional
``export`` prefix, and ``KEY=value`` where the value is unquoted or wrapped in
matching single or double quotes. Unquoted values are taken literally (``#``
does not start an inline comment) and stripped of surrounding whitespace.

Findings never contain values, are sorted by line then rule, and only the
Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_SECRET_PATTERNS",
    "EnvEntry",
    "EnvFinding",
    "EnvLintError",
    "EnvLintReport",
    "lint_env",
    "parse_env",
]

DEFAULT_SECRET_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
    "slack-token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b",
    "private-key": r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
}

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_QUOTES = ("'", '"')


class EnvLintError(ValueError):
    """Raised when ``.env`` text or lint options are malformed."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    line: int
    key: str
    value: str
    quoted: bool
    has_unquoted_whitespace: bool


@dataclass(frozen=True)
class EnvFinding:
    """One lint problem; ``message`` never includes the value."""

    line: int
    rule: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries in file order and findings sorted by line then rule."""

    entries: tuple[EnvEntry, ...]
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def _parse_value(raw: str, line: int) -> tuple[str, bool, bool]:
    """Return ``(value, quoted, has_unquoted_whitespace)`` for the text after ``=``."""
    stripped = raw.strip()
    if stripped[:1] in _QUOTES:
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvLintError(f"line {line}: unterminated {quote} quote")
        if end != len(stripped) - 1:
            raise EnvLintError(f"line {line}: unexpected text after closing quote")
        return stripped[1:end], True, False
    return stripped, False, any(ch.isspace() for ch in raw)


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, raw_line in enumerate(text.splitlines(), start=1):
        content = raw_line.lstrip()
        if not content or content.startswith("#"):
            continue
        export = _EXPORT.match(content)
        if export:
            content = content[export.end() :]
        key, sep, raw_value = content.partition("=")
        if not sep:
            raise EnvLintError(f"line {number}: expected KEY=value")
        key = key.strip()
        if not _KEY.fullmatch(key):
            raise EnvLintError(f"line {number}: invalid key {key!r}")
        value, quoted, has_whitespace = _parse_value(raw_value, number)
        entries.append(EnvEntry(number, key, value, quoted, has_whitespace))
    return tuple(entries)


def _compile_patterns(patterns: Mapping[str, str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise EnvLintError("secret_patterns must be a mapping of name to regex")
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for name, pattern in sorted(patterns.items(), key=lambda item: str(item[0])):
        if not isinstance(name, str) or not name.strip():
            raise EnvLintError("secret pattern names must be non-empty strings")
        if not isinstance(pattern, str) or not pattern:
            raise EnvLintError(f"secret pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(pattern)))
        except re.error as exc:
            raise EnvLintError(f"secret pattern {name!r} is not a valid regex: {exc}") from exc
    return tuple(compiled)


def lint_env(text: str, *, secret_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse ``text`` and report duplicate keys, unquoted whitespace and secret-like values."""
    patterns = _compile_patterns(DEFAULT_SECRET_PATTERNS if secret_patterns is None else secret_patterns)
    entries = parse_env(text)
    findings: list[EnvFinding] = []
    first_line: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_line:
            findings.append(
                EnvFinding(
                    entry.line,
                    "duplicate-key",
                    entry.key,
                    f"{entry.key} is already defined on line {first_line[entry.key]}",
                )
            )
        else:
            first_line[entry.key] = entry.line
        if entry.has_unquoted_whitespace:
            findings.append(
                EnvFinding(
                    entry.line,
                    "unquoted-whitespace",
                    entry.key,
                    f"{entry.key} has whitespace in an unquoted value; quote it or remove the whitespace",
                )
            )
        matched = [name for name, regex in patterns if regex.search(entry.value)]
        if matched:
            findings.append(
                EnvFinding(
                    entry.line,
                    "secret-value",
                    entry.key,
                    f"{entry.key} looks like a secret ({', '.join(matched)})",
                )
            )
    findings.sort(key=lambda finding: (finding.line, finding.rule))
    return EnvLintReport(entries, tuple(findings))

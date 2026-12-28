"""Deterministic, stdlib-only linter for ``.env`` file contents (variant d28b-102).

``parse_env`` turns ``.env`` text into :class:`EnvEntry` records and raises
:class:`EnvLintError` on the first malformed line.  ``lint_env`` parses the
same text but reports every problem as an :class:`EnvIssue` instead:

- ``malformed``: a line that is not ``KEY=value`` (missing ``=``, invalid key,
  unterminated quote, or text after a closing quote);
- ``duplicate-key``: a key already assigned on an earlier line;
- ``unquoted-whitespace``: an unquoted value containing whitespace;
- ``secret-value``: a value matching a forbidden secret-like pattern.

Supported syntax: blank lines, ``#`` comments, an optional ``export`` prefix,
unquoted values with an optional `` # comment`` suffix, and single-line
``'...'`` or ``"..."`` values taken literally (no escape processing).
Issue messages never include values, so nothing secret is echoed back.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_SECRET_PATTERNS: tuple[str, ...] = (
    r"AKIA[0-9A-Z]{16}",
    r"gh[pousr]_[A-Za-z0-9]{36,}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_RE = re.compile(r"^export\s+")
_INLINE_COMMENT_RE = re.compile(r"\s+#")
_WHITESPACE_RE = re.compile(r"\s")


class EnvLintError(ValueError):
    """Raised for malformed ``.env`` text or invalid lint options."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``key`` is ``None`` for malformed lines."""

    line: int
    code: str
    key: str | None
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Entries in file order and issues sorted by line, then code."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no issues were found."""
        return not self.issues


@dataclass(frozen=True)
class _ParsedLine:
    entry: EnvEntry
    unquoted_whitespace: bool


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries, raising on the first malformed line."""
    entries: list[EnvEntry] = []
    for number, line in _content_lines(text):
        parsed = _parse_line(line, number)
        if isinstance(parsed, str):
            raise EnvLintError(f"line {number}: {parsed}")
        entries.append(parsed.entry)
    return tuple(entries)


def lint_env(
    text: str,
    *,
    secret_patterns: Sequence[str | re.Pattern[str]] = DEFAULT_SECRET_PATTERNS,
) -> EnvLintReport:
    """Lint ``.env`` text, reporting every issue instead of raising.

    ``secret_patterns`` are regular expressions searched for in each value; an
    empty sequence disables the secret check.  Raises :class:`TypeError` for
    non-string text or a non-sequence of patterns and :class:`EnvLintError`
    for empty or invalid patterns.
    """
    patterns = _compile_patterns(secret_patterns)
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}

    for number, line in _content_lines(text):
        parsed = _parse_line(line, number)
        if isinstance(parsed, str):
            issues.append(EnvIssue(number, "malformed", None, parsed))
            continue
        entry = parsed.entry
        entries.append(entry)

        if entry.key in first_seen:
            message = f"{entry.key} already assigned on line {first_seen[entry.key]}"
            issues.append(EnvIssue(number, "duplicate-key", entry.key, message))
        else:
            first_seen[entry.key] = number

        if parsed.unquoted_whitespace:
            message = f"unquoted value of {entry.key} contains whitespace"
            issues.append(EnvIssue(number, "unquoted-whitespace", entry.key, message))

        if any(pattern.search(entry.value) for pattern in patterns):
            message = f"value of {entry.key} looks like a secret"
            issues.append(EnvIssue(number, "secret-value", entry.key, message))

    issues.sort(key=lambda issue: (issue.line, issue.code))
    return EnvLintReport(tuple(entries), tuple(issues))


def _content_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line number, line)`` pairs, skipping blanks and comments."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    lines = text.removeprefix(_BOM).splitlines()
    return [
        (number, line.lstrip())
        for number, line in enumerate(lines, start=1)
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _parse_line(line: str, number: int) -> _ParsedLine | str:
    """Parse one non-blank, non-comment line; return an error message on failure."""
    body = _EXPORT_RE.sub("", line, count=1)
    key_part, separator, raw_value = body.partition("=")
    if not separator:
        return "expected KEY=value"
    key = key_part.strip()
    if not _KEY_RE.fullmatch(key):
        return "invalid key name"

    stripped = raw_value.lstrip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        closing = stripped.find(quote, 1)
        if closing == -1:
            return "unterminated quoted value"
        rest = stripped[closing + 1 :]
        if rest.strip() and not _INLINE_COMMENT_RE.match(rest):
            return "unexpected text after quoted value"
        return _ParsedLine(EnvEntry(key, stripped[1:closing], number, True), False)

    value = _INLINE_COMMENT_RE.split(raw_value, maxsplit=1)[0]
    has_whitespace = bool(_WHITESPACE_RE.search(value))
    return _ParsedLine(EnvEntry(key, value.strip(), number, False), has_whitespace)


def _compile_patterns(
    patterns: Sequence[str | re.Pattern[str]],
) -> tuple[re.Pattern[str], ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("secret_patterns must be a sequence of patterns")
    compiled: list[re.Pattern[str]] = []
    for index, pattern in enumerate(patterns):
        source = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
        if not isinstance(source, str):
            raise TypeError(f"secret_patterns[{index}] must be a str or str re.Pattern")
        if not source:
            raise EnvLintError(f"secret_patterns[{index}] must not be empty")
        try:
            compiled.append(re.compile(pattern))
        except re.error as exc:
            raise EnvLintError(f"secret_patterns[{index}] is not a valid regex: {exc}") from None
    return tuple(compiled)

"""Deterministic, stdlib-only lint for ``.env`` files (variant d28b-092).

``lint_env`` parses ``.env`` text into :class:`EnvEntry` records and reports
:class:`EnvIssue` findings for four rules:

- ``malformed``: a line that is not blank, not a ``#`` comment and not a
  valid ``KEY=VALUE`` assignment (missing ``=``, invalid key, unterminated
  quote, or text after a closing quote);
- ``duplicate-key``: a key that was already assigned on an earlier line;
- ``unquoted-whitespace``: an unquoted value containing whitespace, which
  shells and most loaders split or trim inconsistently;
- ``secret-value``: a value matching a forbidden secret-like pattern.

Supported syntax: an optional ``export`` prefix, keys matching
``[A-Za-z_][A-Za-z0-9_]*``, single- or double-quoted values (taken
literally, no escapes, single line) and inline comments introduced by
whitespace followed by ``#``.  Issues are sorted by line, then rule, then
message, so output is stable for identical input.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_FORBIDDEN_PATTERNS",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintReport",
    "RULE_DUPLICATE_KEY",
    "RULE_MALFORMED",
    "RULE_SECRET_VALUE",
    "RULE_UNQUOTED_WHITESPACE",
    "lint_env",
    "lint_env_file",
]

RULE_MALFORMED = "malformed"
RULE_DUPLICATE_KEY = "duplicate-key"
RULE_UNQUOTED_WHITESPACE = "unquoted-whitespace"
RULE_SECRET_VALUE = "secret-value"

DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "slack-token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b",
}

_BOM = chr(0xFEFF)
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_RE = re.compile(r"export[ \t]+")
_INLINE_COMMENT_RE = re.compile(r"[ \t]+#")
_TRAILER_RE = re.compile(r"[ \t]*(?:#.*)?")
_WHITESPACE_RE = re.compile(r"\s")


class EnvLintError(ValueError):
    """Raised for invalid arguments to :func:`lint_env`."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=VALUE`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``key`` is ``None`` for malformed lines."""

    line: int
    rule: str
    message: str
    key: str | None = None


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed entries in file order and issues in deterministic order."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def values(self) -> dict[str, str]:
        """Return the effective mapping; a later duplicate overrides earlier."""
        return {entry.key: entry.value for entry in self.entries}


def _compile_patterns(
    patterns: Mapping[str, str] | None,
) -> list[tuple[str, re.Pattern[str]]]:
    if patterns is None:
        patterns = DEFAULT_FORBIDDEN_PATTERNS
    if not isinstance(patterns, Mapping):
        raise EnvLintError("forbidden_patterns must be a mapping of name to regex")
    compiled = []
    for name, pattern in sorted(patterns.items()):
        if not isinstance(name, str) or not name.strip():
            raise EnvLintError("forbidden pattern names must be non-empty strings")
        if not isinstance(pattern, str) or not pattern:
            raise EnvLintError(f"forbidden pattern {name!r} must be a non-empty string")
        try:
            compiled.append((name, re.compile(pattern)))
        except re.error as exc:
            raise EnvLintError(f"forbidden pattern {name!r} is invalid: {exc}") from exc
    return compiled


def _parse_value(raw: str) -> tuple[str, bool, bool] | None:
    """Return ``(value, quoted, has_unquoted_whitespace)`` or ``None``."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1 or not _TRAILER_RE.fullmatch(raw[end + 1 :]):
            return None
        return raw[1:end], True, False
    comment = _INLINE_COMMENT_RE.search(raw)
    value = raw[: comment.start()] if comment else raw
    return value.strip(), False, bool(_WHITESPACE_RE.search(value))


def _parse_line(text: str) -> tuple[str, str, bool, bool] | str:
    """Return ``(key, value, quoted, whitespace)`` or a malformed reason."""
    body = text.lstrip(" \t")
    export = _EXPORT_RE.match(body)
    if export:
        body = body[export.end() :]
    key, sep, raw = body.partition("=")
    if not sep:
        return "expected KEY=VALUE"
    key = key.rstrip(" \t")
    if not _KEY_RE.fullmatch(key):
        return f"invalid key {key!r}"
    parsed = _parse_value(raw)
    if parsed is None:
        return f"unterminated or trailing text after quoted value for {key!r}"
    return (key, *parsed)


def lint_env(
    text: str, *, forbidden_patterns: Mapping[str, str] | None = None
) -> EnvLintReport:
    """Parse and lint ``.env`` ``text``.

    ``forbidden_patterns`` maps a rule name to a regex searched in every
    value; ``None`` uses :data:`DEFAULT_FORBIDDEN_PATTERNS` and an empty
    mapping disables the secret check.  Matched values are never echoed in
    messages.  Raises :class:`TypeError` if ``text`` is not a string and
    :class:`EnvLintError` for invalid patterns.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    patterns = _compile_patterns(forbidden_patterns)
    if text.startswith(_BOM):
        text = text[len(_BOM) :]

    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for number, line in enumerate(_LINE_BREAK_RE.split(text), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed = _parse_line(line)
        if isinstance(parsed, str):
            issues.append(EnvIssue(number, RULE_MALFORMED, parsed))
            continue
        key, value, quoted, whitespace = parsed
        entries.append(EnvEntry(key, value, number, quoted))
        if key in first_seen:
            issues.append(
                EnvIssue(
                    number,
                    RULE_DUPLICATE_KEY,
                    f"{key} already defined on line {first_seen[key]}",
                    key,
                )
            )
        else:
            first_seen[key] = number
        if whitespace:
            issues.append(
                EnvIssue(
                    number,
                    RULE_UNQUOTED_WHITESPACE,
                    f"{key} has unquoted whitespace; wrap the value in quotes",
                    key,
                )
            )
        for name, pattern in patterns:
            if pattern.search(value):
                issues.append(
                    EnvIssue(
                        number,
                        RULE_SECRET_VALUE,
                        f"{key} value matches forbidden pattern {name!r}",
                        key,
                    )
                )

    issues.sort(key=lambda issue: (issue.line, issue.rule, issue.message))
    return EnvLintReport(tuple(entries), tuple(issues))


def lint_env_file(
    path: str | os.PathLike[str],
    *,
    forbidden_patterns: Mapping[str, str] | None = None,
) -> EnvLintReport:
    """Read ``path`` as UTF-8 and lint it with :func:`lint_env`."""
    with open(path, encoding="utf-8", newline="") as handle:
        return lint_env(handle.read(), forbidden_patterns=forbidden_patterns)

"""Parse ``.env`` text and lint it for common mistakes (variant d28b-042).

``lint_env(text)`` parses ``KEY=value`` lines and reports:

- ``malformed-line``: a non-blank, non-comment line without ``=``, with an
  invalid key, or with an unterminated or trailing-garbage quoted value;
- ``duplicate-key``: a key defined again after its first definition;
- ``unquoted-whitespace``: whitespace around ``=`` or inside/after an unquoted
  value, which dotenv loaders treat inconsistently;
- ``forbidden-value``: a value matching a secret-like pattern (AWS access key
  ids, GitHub and Slack tokens, private key blocks, or caller-supplied rules).

Grammar: blank lines and lines starting with ``#`` are ignored, an optional
``export `` prefix is accepted, values may be wrapped in single or double quotes
(taken literally, no escape processing), and an unquoted value ends at a ``#``
preceded by whitespace. Messages never echo values, so reports are safe to log.
Only the standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_FORBIDDEN_PATTERNS",
    "DUPLICATE_KEY",
    "FORBIDDEN_VALUE",
    "MALFORMED_LINE",
    "UNQUOTED_WHITESPACE",
    "EnvEntry",
    "EnvIssue",
    "EnvLintReport",
    "lint_env",
]

MALFORMED_LINE = "malformed-line"
DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
FORBIDDEN_VALUE = "forbidden-value"

DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = {
    "aws-access-key-id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github-token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
    "private-key": r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    "slack-token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b",
}

_BOM = chr(0xFEFF)
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_INLINE_COMMENT = re.compile(r"\s#")
_QUOTES = ("'", '"')


@dataclass(frozen=True)
class EnvEntry:
    """One parsed assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint finding; ``key`` is empty for malformed lines."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Entries in file order and issues sorted by line, then code."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def lint_env(text: str, *, forbidden_patterns: Mapping[str, str] | None = None) -> EnvLintReport:
    """Parse ``text`` as a ``.env`` file and lint it.

    ``forbidden_patterns`` maps rule names to regular expressions and replaces
    ``DEFAULT_FORBIDDEN_PATTERNS`` when given; rules are tried in name order.
    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for
    empty rule names or invalid regular expressions.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    rules = _compile_rules(DEFAULT_FORBIDDEN_PATTERNS if forbidden_patterns is None else forbidden_patterns)

    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        line = raw.lstrip()
        if not line or line.startswith("#"):
            continue
        parsed = _parse_assignment(line)
        if isinstance(parsed, str):
            issues.append(EnvIssue(number, MALFORMED_LINE, "", parsed))
            continue
        key, value, quoted, whitespace = parsed
        entries.append(EnvEntry(key, value, number, quoted))
        if whitespace:
            issues.append(EnvIssue(number, UNQUOTED_WHITESPACE, key, whitespace))
        if key in first_seen:
            message = f"duplicate key {key!r} (first defined on line {first_seen[key]})"
            issues.append(EnvIssue(number, DUPLICATE_KEY, key, message))
        else:
            first_seen[key] = number
        rule = next((name for name, pattern in rules if pattern.search(value)), None)
        if rule is not None:
            issues.append(EnvIssue(number, FORBIDDEN_VALUE, key, f"value of {key!r} matches forbidden pattern {rule!r}"))

    issues.sort(key=lambda issue: (issue.line, issue.code))
    return EnvLintReport(tuple(entries), tuple(issues))


def _compile_rules(patterns: Mapping[str, str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise TypeError(f"forbidden_patterns must be a mapping, not {type(patterns).__name__}")
    rules = []
    for name in sorted(patterns, key=str):
        pattern = patterns[name]
        if not isinstance(name, str) or not isinstance(pattern, str):
            raise TypeError("forbidden_patterns must map str rule names to str patterns")
        if not name.strip():
            raise ValueError("forbidden pattern names must be non-empty")
        if not pattern:
            raise ValueError(f"forbidden pattern {name!r} must be non-empty")
        try:
            rules.append((name, re.compile(pattern)))
        except re.error as exc:
            raise ValueError(f"forbidden pattern {name!r} is not a valid regular expression: {exc}") from None
    return tuple(rules)


def _parse_assignment(line: str) -> tuple[str, str, bool, str] | str:
    """Return ``(key, value, quoted, whitespace_message)`` or an error message."""
    export = _EXPORT.match(line)
    if export:
        line = line[export.end() :]
    key_part, sep, rest = line.partition("=")
    if not sep:
        return "expected KEY=value"
    key = key_part.rstrip()
    if not _KEY.fullmatch(key):
        return "invalid key name"
    whitespace = "whitespace before '='" if key != key_part else ""

    value_part = rest.lstrip()
    if value_part[:1] in _QUOTES:
        end = value_part.find(value_part[0], 1)
        if end == -1:
            return "unterminated quoted value"
        trailer = value_part[end + 1 :].strip()
        if trailer and not trailer.startswith("#"):
            return "unexpected text after quoted value"
        if not whitespace and value_part != rest:
            whitespace = "whitespace after '='"
        return key, value_part[1:end], True, whitespace

    comment = _INLINE_COMMENT.search(rest)
    value = rest[: comment.start()] if comment else rest
    if not whitespace and any(char.isspace() for char in value):
        whitespace = "unquoted value contains whitespace"
    return key, value.strip(), False, whitespace

"""Parse ``.env`` files and lint them for common mistakes (variant d28b-022).

``parse_env(text)`` returns the assignments of a ``.env`` document and raises
``EnvLintError`` on the first malformed line. ``lint_env(text)`` never raises
for bad content; it reports every problem as an ``EnvIssue``:

- ``malformed``: a non-blank, non-comment line that is not ``KEY=VALUE``
  (optionally prefixed with ``export``), has an invalid key, an unterminated
  quote, or trailing text after a closing quote;
- ``duplicate-key``: a key assigned again after an earlier line;
- ``unquoted-whitespace``: an unquoted value with leading, trailing or inner
  whitespace (a `` # comment`` after the value is allowed);
- ``forbidden-value``: a value matching a secret-like pattern, such as an AWS
  access key id or a private key header. Messages never include the value.

Quoted values are taken literally up to the next matching quote; no escape
sequences are interpreted. Only the Python standard library is used and
results are deterministic: issues are ordered by line, then in the rule order
above, and forbidden patterns are tried in sorted label order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "DEFAULT_FORBIDDEN_PATTERNS",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintReport",
    "lint_env",
    "parse_env",
]

MALFORMED = "malformed"
DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
FORBIDDEN_VALUE = "forbidden-value"

# Label -> pattern for values that must never be committed to a .env file.
DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = MappingProxyType(
    {
        "AWS access key id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        "GitHub token": r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
        "Slack token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b",
        "private key": r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
        "URL credentials": r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@",
    }
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_INLINE_COMMENT = re.compile(r"\s+#")


class EnvLintError(ValueError):
    """Raised for invalid arguments and, by ``parse_env``, malformed lines."""


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=VALUE`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One lint problem; ``key`` is empty when the line could not be parsed."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _ParsedLine:
    entry: EnvEntry
    unquoted_whitespace: bool


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    return text


def _compile_patterns(patterns: object) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if not isinstance(patterns, Mapping):
        raise TypeError(f"forbidden_patterns must be a mapping, not {type(patterns).__name__}")
    compiled = []
    for label in sorted(patterns, key=str):
        pattern = patterns[label]
        if not isinstance(label, str) or not label.strip():
            raise EnvLintError("forbidden pattern labels must be non-empty strings")
        if isinstance(pattern, re.Pattern):
            compiled.append((label, pattern))
            continue
        if not isinstance(pattern, str):
            raise TypeError(f"forbidden pattern {label!r} must be a str or re.Pattern")
        if not pattern:
            raise EnvLintError(f"forbidden pattern {label!r} must not be empty")
        try:
            compiled.append((label, re.compile(pattern)))
        except re.error as exc:
            raise EnvLintError(f"forbidden pattern {label!r} is not a valid regex: {exc}") from None
    return tuple(compiled)


def _parse_line(line: str, number: int) -> _ParsedLine | None:
    """Parse one physical line; ``None`` for blanks and comments."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    name, sep, raw_value = line.partition("=")
    if not sep:
        raise EnvLintError(f"line {number}: expected KEY=VALUE")
    export = _EXPORT.match(name)
    key = name[export.end() :] if export else name
    if not _KEY.fullmatch(key):
        raise EnvLintError(f"line {number}: invalid key {key!r}")

    if raw_value[:1] in ("'", '"'):
        quote = raw_value[0]
        end = raw_value.find(quote, 1)
        if end == -1:
            raise EnvLintError(f"line {number}: unterminated {quote} quote for {key}")
        rest = raw_value[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvLintError(f"line {number}: unexpected text after closing quote for {key}")
        return _ParsedLine(EnvEntry(key, raw_value[1:end], number, True), False)

    value = _INLINE_COMMENT.split(raw_value, maxsplit=1)[0]
    has_whitespace = any(char.isspace() for char in value)
    return _ParsedLine(EnvEntry(key, value.strip(), number, False), has_whitespace)


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return every assignment in file order; raise ``EnvLintError`` on a malformed line."""
    entries = []
    for number, line in enumerate(_check_text(text).splitlines(), start=1):
        parsed = _parse_line(line, number)
        if parsed is not None:
            entries.append(parsed.entry)
    return tuple(entries)


def lint_env(
    text: str,
    *,
    forbidden_patterns: Mapping[str, str | re.Pattern[str]] = DEFAULT_FORBIDDEN_PATTERNS,
) -> EnvLintReport:
    """Parse ``text`` and report malformed lines, duplicates, whitespace and secrets."""
    rules = _compile_patterns(forbidden_patterns)
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}

    for number, line in enumerate(_check_text(text).splitlines(), start=1):
        try:
            parsed = _parse_line(line, number)
        except EnvLintError as exc:
            issues.append(EnvIssue(number, MALFORMED, "", str(exc)))
            continue
        if parsed is None:
            continue
        entry = parsed.entry
        entries.append(entry)

        if entry.key in first_seen:
            message = f"{entry.key} is already defined on line {first_seen[entry.key]}"
            issues.append(EnvIssue(number, DUPLICATE_KEY, entry.key, message))
        else:
            first_seen[entry.key] = number
        if parsed.unquoted_whitespace:
            message = f"value of {entry.key} contains unquoted whitespace"
            issues.append(EnvIssue(number, UNQUOTED_WHITESPACE, entry.key, message))
        for label, pattern in rules:
            if pattern.search(entry.value):
                message = f"value of {entry.key} matches forbidden pattern: {label}"
                issues.append(EnvIssue(number, FORBIDDEN_VALUE, entry.key, message))
                break

    return EnvLintReport(tuple(entries), tuple(issues))

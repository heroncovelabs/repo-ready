"""Deterministic lint for ``.env`` files (variant d28b-152).

``lint_env`` parses ``KEY=value`` assignments and reports:

- ``malformed``: a line that is not a blank line, a ``#`` comment or a valid
  assignment (missing ``=``, invalid key name, unterminated quote, or text
  after a closing quote that is not a comment);
- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: whitespace around the key, or inside / around an
  unquoted value (whitespace before an inline ``# comment`` is allowed);
- ``secret-value``: a value that looks like a real credential, either by its
  shape (cloud keys, tokens, PEM private keys) or because a secret-named key
  (``*PASSWORD*``, ``*TOKEN*``, ``*SECRET*``, ...) holds a non-placeholder
  value.  Messages never echo the offending value.

An optional ``export`` prefix is accepted.  Single-quoted values are literal;
double-quoted values understand the ``\\\\``, ``\\"``, ``\\n`` and ``\\t``
escapes.  Issues are ordered by line number, then rule code, then key, so the
result is stable for identical input.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DUPLICATE_KEY",
    "MALFORMED",
    "SECRET_VALUE",
    "UNQUOTED_WHITESPACE",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintReport",
    "lint_env",
    "lint_env_file",
    "parse_env",
]

MALFORMED = "malformed"
DUPLICATE_KEY = "duplicate-key"
UNQUOTED_WHITESPACE = "unquoted-whitespace"
SECRET_VALUE = "secret-value"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_EXPORT_RE = re.compile(r"^export[ \t]+")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INLINE_COMMENT_RE = re.compile(r"[ \t]+#.*$")
_DOUBLE_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t"}

_SECRET_KEY_RE = re.compile(
    r"(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL)",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"^(?:\$\{[A-Za-z_][A-Za-z0-9_]*\}|<[^<>]+>)$")
_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


class EnvLintError(ValueError):
    """Raised by :func:`parse_env` for a malformed line."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


@dataclass(frozen=True)
class EnvEntry:
    """One parsed ``KEY=value`` assignment (``line`` is 1-based)."""

    line: int
    key: str
    value: str
    quoted: bool


@dataclass(frozen=True, order=True)
class EnvIssue:
    """One lint finding; instances sort by line, code, key and message."""

    line: int
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    """Result of :func:`lint_env`: parsed entries plus sorted issues."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class _ParsedLine:
    entry: EnvEntry
    whitespace: tuple[str, ...]


def _lines(text: object) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return _LINE_SPLIT_RE.split(text.removeprefix(_BOM))


def _parse_quoted(rest: str) -> str:
    """Return the value of a quoted ``rest``; raise ``ValueError`` if malformed."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            break
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    else:
        raise ValueError(f"unterminated {quote} quote")
    trailing = rest[index + 1 :].strip(" \t")
    if trailing and not trailing.startswith("#"):
        raise ValueError("unexpected text after closing quote")
    return "".join(chars)


def _parse_line(number: int, raw: str) -> _ParsedLine | None:
    """Parse one line; ``None`` for blank/comment lines, ``ValueError`` if malformed."""
    stripped = raw.lstrip(" \t")
    if not stripped.strip(" \t") or stripped.startswith("#"):
        return None
    stripped = _EXPORT_RE.sub("", stripped, count=1)
    if "=" not in stripped:
        raise ValueError("missing '=' in assignment")
    raw_key, rest = stripped.split("=", 1)
    key = raw_key.rstrip(" \t")
    if not _KEY_RE.match(key):
        raise ValueError(f"invalid key name {key!r}")

    whitespace: list[str] = []
    if key != raw_key:
        whitespace.append("whitespace before '='")
    if rest.lstrip(" \t")[:1] in ("'", '"'):
        if rest[:1] in (" ", "\t"):
            whitespace.append("whitespace after '='")
        value = _parse_quoted(rest.lstrip(" \t"))
        quoted = True
    else:
        value = _INLINE_COMMENT_RE.sub("", rest)
        if value != value.strip(" \t"):
            whitespace.append("unquoted value has leading or trailing whitespace")
        value = value.strip(" \t")
        if any(char.isspace() for char in value):
            whitespace.append("unquoted value contains whitespace")
        quoted = False
    return _ParsedLine(EnvEntry(number, key, value, quoted), tuple(whitespace))


def _secret_reason(key: str, value: str) -> str | None:
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(value):
            return f"value looks like a {label}"
    if value and _SECRET_KEY_RE.search(key) and not _PLACEHOLDER_RE.match(value):
        return "secret-named key has a non-placeholder value"
    return None


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``text`` strictly, raising :class:`EnvLintError` on the first malformed line."""
    entries: list[EnvEntry] = []
    for number, raw in enumerate(_lines(text), start=1):
        try:
            parsed = _parse_line(number, raw)
        except ValueError as exc:
            raise EnvLintError(number, str(exc)) from None
        if parsed is not None:
            entries.append(parsed.entry)
    return tuple(entries)


def lint_env(text: str) -> EnvLintReport:
    """Lint ``text`` as a ``.env`` file; malformed lines become issues, not errors."""
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_seen: dict[str, int] = {}
    for number, raw in enumerate(_lines(text), start=1):
        try:
            parsed = _parse_line(number, raw)
        except ValueError as exc:
            issues.append(EnvIssue(number, MALFORMED, "", str(exc)))
            continue
        if parsed is None:
            continue
        entry = parsed.entry
        entries.append(entry)
        if entry.key in first_seen:
            first = first_seen[entry.key]
            message = f"duplicate key {entry.key!r} (first defined on line {first})"
            issues.append(EnvIssue(number, DUPLICATE_KEY, entry.key, message))
        else:
            first_seen[entry.key] = number
        for message in parsed.whitespace:
            issues.append(EnvIssue(number, UNQUOTED_WHITESPACE, entry.key, message))
        reason = _secret_reason(entry.key, entry.value)
        if reason is not None:
            issues.append(EnvIssue(number, SECRET_VALUE, entry.key, reason))
    return EnvLintReport(tuple(entries), tuple(sorted(issues)))


def lint_env_file(path: str | os.PathLike[str]) -> EnvLintReport:
    """Read ``path`` as UTF-8 and lint it with :func:`lint_env`."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be str or os.PathLike, not {type(path).__name__}")
    return lint_env(Path(path).read_text(encoding="utf-8"))

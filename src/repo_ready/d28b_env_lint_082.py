"""Parse ``.env`` text and lint it for common mistakes (variant d28b-082).

``parse_env(text)`` turns ``.env`` text into ``EnvEntry`` records and raises
``EnvLintError`` on the first malformed line. ``lint_env(text)`` parses the
same text and reports:

- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: an unquoted value containing whitespace, which
  shells and most loaders split or truncate;
- ``secret-value``: a value shaped like a real credential (AWS access key id,
  GitHub or Slack token, private key header, or a URL with an embedded
  password). Messages never echo the value itself.

Supported syntax: blank lines, ``#`` comment lines, an optional ``export``
prefix, ``KEY=value`` with keys matching ``[A-Za-z_][A-Za-z0-9_]*``, single or
double quoted values (no escape sequences), and inline comments introduced
by whitespace followed by ``#``. Only the Python standard library is used and
results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["EnvEntry", "EnvFinding", "EnvLintError", "EnvLintReport", "lint_env", "parse_env"]

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_INLINE_COMMENT = re.compile(r"\s+#")
_QUOTES = ("'", '"')

# (message, pattern) for value shapes that must never be committed.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("URL with embedded password", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@", re.IGNORECASE)),
)


class EnvLintError(ValueError):
    """Raised for malformed ``.env`` input; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment; ``line`` is 1-based."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvFinding:
    """One lint problem attached to the assignment on ``line``."""

    line: int
    key: str
    rule: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    entries: tuple[EnvEntry, ...]
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def _parse_value(raw: str, line: int) -> tuple[str, bool]:
    raw = raw.strip()
    if raw[:1] in _QUOTES:
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvLintError(line, f"unterminated {quote} quote")
        rest = raw[end + 1 :]
        if rest and not _INLINE_COMMENT.match(rest):
            raise EnvLintError(line, "unexpected text after closing quote")
        return raw[1:end], True
    if raw.startswith("#"):
        return "", False
    comment = _INLINE_COMMENT.search(raw)
    if comment:
        raw = raw[: comment.start()]
    return raw, False


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if "\x00" in line:
            raise EnvLintError(number, "NUL character")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        export = _EXPORT.match(stripped)
        if export:
            stripped = stripped[export.end() :]
        key, sep, raw = stripped.partition("=")
        if not sep:
            raise EnvLintError(number, "missing '='")
        key = key.rstrip()
        if not _KEY.fullmatch(key):
            raise EnvLintError(number, f"invalid key {key!r}")
        value, quoted = _parse_value(raw, number)
        entries.append(EnvEntry(key, value, number, quoted))
    return tuple(entries)


def lint_env(text: str) -> EnvLintReport:
    """Parse ``text`` and report findings sorted by line, then rule."""
    entries = parse_env(text)
    findings: list[EnvFinding] = []
    first_line: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_line:
            message = f"{entry.key} already assigned on line {first_line[entry.key]}"
            findings.append(EnvFinding(entry.line, entry.key, "duplicate-key", message))
        else:
            first_line[entry.key] = entry.line
        if not entry.quoted and any(ch.isspace() for ch in entry.value):
            message = f"{entry.key} has whitespace in an unquoted value"
            findings.append(EnvFinding(entry.line, entry.key, "unquoted-whitespace", message))
        for label, pattern in _SECRET_RULES:
            if pattern.search(entry.value):
                message = f"{entry.key} holds a secret-like value ({label})"
                findings.append(EnvFinding(entry.line, entry.key, "secret-value", message))
                break
    findings.sort(key=lambda f: (f.line, f.rule))
    return EnvLintReport(entries, tuple(findings))

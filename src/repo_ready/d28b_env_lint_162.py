"""Parse ``.env`` text and lint it for common mistakes (variant d28b-162).

``parse_env(text)`` turns ``.env`` text into ``EnvEntry`` records and raises
``EnvLintError`` on lines it cannot parse. ``lint_env(text)`` parses the text
and reports:

- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: an unquoted value with leading or embedded
  whitespace, which shells and dotenv loaders disagree on;
- ``secret-value``: a value shaped like a real credential (AWS access key id,
  GitHub or Slack token, private key header).

Supported syntax: blank lines, ``#`` comment lines, an optional ``export``
prefix, ``KEY=value``, single-quoted literal values, double-quoted values with
``\\"``, ``\\\\`` and ``\\n`` escapes, and `` #`` inline comments. Findings never
contain the raw value, are sorted by line then code, and only the Python
standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["EnvEntry", "EnvFinding", "EnvLintError", "EnvLintReport", "lint_env", "parse_env"]

_BOM = "\N{BYTE ORDER MARK}"
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_INLINE_COMMENT = re.compile(r"\s#")
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}

# (description, pattern) for value shapes that must never be committed.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("an AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("a GitHub token", re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b")),
    ("a Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("a private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
)


class EnvLintError(ValueError):
    """Raised when ``.env`` text contains a line that cannot be parsed."""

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
    """One lint problem; ``message`` never includes the raw value."""

    line: int
    key: str
    code: str
    message: str


@dataclass(frozen=True)
class EnvLintReport:
    entries: tuple[EnvEntry, ...]
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env`` text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    entries: list[EnvEntry] = []
    for number, raw_line in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        line = raw_line.removesuffix("\r").strip()
        if not line or line.startswith("#"):
            continue
        entries.append(_parse_assignment(line, number))
    return tuple(entries)


def lint_env(text: str) -> EnvLintReport:
    """Parse ``.env`` text and report duplicate keys, unquoted whitespace and secrets."""
    entries = parse_env(text)
    findings: list[EnvFinding] = []
    first_seen: dict[str, int] = {}
    for entry in entries:
        if entry.key in first_seen:
            findings.append(
                EnvFinding(entry.line, entry.key, "duplicate-key", f"{entry.key} already set on line {first_seen[entry.key]}")
            )
        else:
            first_seen[entry.key] = entry.line
        for description, pattern in _SECRET_RULES:
            if pattern.search(entry.value):
                findings.append(EnvFinding(entry.line, entry.key, "secret-value", f"{entry.key} looks like {description}"))
                break
        if not entry.quoted and any(char.isspace() for char in entry.value):
            findings.append(
                EnvFinding(entry.line, entry.key, "unquoted-whitespace", f"{entry.key} has whitespace in an unquoted value")
            )
    findings.sort(key=lambda finding: (finding.line, finding.code))
    return EnvLintReport(entries, tuple(findings))


def _parse_assignment(line: str, number: int) -> EnvEntry:
    export = _EXPORT.match(line)
    if export:
        line = line[export.end() :]
    key, separator, rest = line.partition("=")
    key = key.strip()
    if not separator:
        raise EnvLintError(number, "expected KEY=VALUE")
    if not _KEY.fullmatch(key):
        raise EnvLintError(number, f"invalid key {key!r}")
    if rest.lstrip()[:1] in ("'", '"'):
        return EnvEntry(key, _parse_quoted(rest.lstrip(), number), number, quoted=True)
    # Unquoted values keep leading whitespace so lint_env can flag it.
    comment = _INLINE_COMMENT.search(rest)
    value = rest[: comment.start()] if comment else rest
    return EnvEntry(key, value.rstrip(), number, quoted=False)


def _parse_quoted(value: str, number: int) -> str:
    quote = value[0]
    chars: list[str] = []
    index = 1
    while index < len(value):
        char = value[index]
        if char == quote:
            trailing = value[index + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise EnvLintError(number, "unexpected text after closing quote")
            return "".join(chars)
        if char == "\\" and quote == '"' and value[index + 1 : index + 2] in _DOUBLE_QUOTE_ESCAPES:
            chars.append(_DOUBLE_QUOTE_ESCAPES[value[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise EnvLintError(number, "unterminated quoted value")

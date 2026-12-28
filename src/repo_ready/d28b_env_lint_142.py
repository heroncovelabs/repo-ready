"""Lint ``.env`` file text (variant d28b-142).

``lint_env(text)`` parses dotenv-style text and reports, in deterministic order:

- ``malformed-line``: a non-blank, non-comment line that is not ``KEY=value``
  (optionally prefixed with ``export``), an invalid key name, an unclosed quote,
  or trailing text after a closing quote;
- ``duplicate-key``: a key assigned again after its first assignment;
- ``unquoted-whitespace``: an unquoted value that contains spaces or tabs;
- ``secret-value``: a value shaped like a credential (AWS access key id, GitHub
  or Slack token, or a private key block header).

Issue messages never contain the value itself, so reports are safe to print.
Only the Python standard library is used. Input is validated strictly: a
non-``str`` argument raises ``TypeError`` and a malformed dataclass field raises
``TypeError`` or ``ValueError``.

Grammar notes: keys match ``[A-Za-z_][A-Za-z0-9_]*``. Single- and double-quoted
values are taken verbatim between the quotes (no escape processing), and must
close on the same line. An unquoted value ends at a `` #`` comment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ISSUE_CODES",
    "EnvEntry",
    "EnvLintIssue",
    "EnvLintReport",
    "lint_env",
]

ISSUE_CODES: tuple[str, ...] = (
    "duplicate-key",
    "malformed-line",
    "secret-value",
    "unquoted-whitespace",
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT_PREFIX = re.compile(r"export[ \t]+")

# (pattern, description) for value shapes that must never be committed to a .env file.
_SECRET_VALUE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "AWS access key id"),
    (re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"), "GitHub token"),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"), "Slack token"),
    (re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"), "private key block"),
)


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment. ``line`` is 1-based; ``value`` is the raw value without quotes."""

    key: str
    value: str
    line: int
    quoted: bool

    def __post_init__(self) -> None:
        _check_str(self.key, "key")
        _check_str(self.value, "value")
        _check_line(self.line)
        if not isinstance(self.quoted, bool):
            raise TypeError(f"quoted must be bool, not {type(self.quoted).__name__}")


@dataclass(frozen=True)
class EnvLintIssue:
    """One problem found at ``line`` (1-based). ``key`` is empty for ``malformed-line`` issues without a key."""

    line: int
    code: str
    key: str
    message: str

    def __post_init__(self) -> None:
        _check_line(self.line)
        _check_str(self.code, "code")
        _check_str(self.key, "key")
        _check_str(self.message, "message")
        if self.code not in ISSUE_CODES:
            raise ValueError(f"unknown issue code: {self.code!r}")


@dataclass(frozen=True)
class EnvLintReport:
    """Parsed assignments in file order, and issues sorted by ``(line, code, key)``."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvLintIssue, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple) or not all(isinstance(e, EnvEntry) for e in self.entries):
            raise TypeError("entries must be a tuple of EnvEntry")
        if not isinstance(self.issues, tuple) or not all(isinstance(i, EnvLintIssue) for i in self.issues):
            raise TypeError("issues must be a tuple of EnvLintIssue")

    @property
    def ok(self) -> bool:
        """True when no issues were found."""
        return not self.issues


def lint_env(text: str) -> EnvLintReport:
    """Parse and lint dotenv-style ``text``.

    Raises ``TypeError`` if ``text`` is not a ``str``. Empty text yields an empty,
    clean report.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")

    entries: list[EnvEntry] = []
    issues: list[EnvLintIssue] = []
    first_line: dict[str, int] = {}

    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed = _parse_line(stripped)
        if isinstance(parsed, str):
            issues.append(EnvLintIssue(number, "malformed-line", "", parsed))
            continue
        key, value, quoted = parsed

        if key in first_line:
            issues.append(
                EnvLintIssue(
                    number,
                    "duplicate-key",
                    key,
                    f"{key} is already assigned on line {first_line[key]}",
                )
            )
        else:
            first_line[key] = number

        if not quoted and re.search(r"[ \t]", value):
            issues.append(
                EnvLintIssue(number, "unquoted-whitespace", key, f"{key} has unquoted whitespace in its value")
            )

        for pattern, description in _SECRET_VALUE_RULES:
            if pattern.search(value):
                issues.append(
                    EnvLintIssue(number, "secret-value", key, f"{key} looks like a {description}; do not commit it")
                )
                break

        entries.append(EnvEntry(key, value, number, quoted))

    issues.sort(key=lambda issue: (issue.line, issue.code, issue.key))
    return EnvLintReport(tuple(entries), tuple(issues))


def _parse_line(line: str) -> tuple[str, str, bool] | str:
    """Parse one stripped, non-comment line. Return ``(key, value, quoted)`` or an error message."""
    body = _EXPORT_PREFIX.sub("", line, count=1)
    name, sep, rest = body.partition("=")
    if not sep:
        return "line is not KEY=value"
    key = name.strip()
    if not _KEY.fullmatch(key):
        return f"invalid key name {key!r}"

    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        return _parse_quoted(key, rest)

    comment = re.search(r"(?:^|[ \t])#", rest)
    if comment:
        rest = rest[: comment.start()]
    return key, rest.strip(), False


def _parse_quoted(key: str, rest: str) -> tuple[str, str, bool] | str:
    quote = rest[0]
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and quote == '"':
            index += 2
            continue
        if char == quote:
            trailer = rest[index + 1 :].strip()
            if trailer and not trailer.startswith("#"):
                return f"unexpected text after closing quote for {key}"
            return key, rest[1:index], True
        index += 1
    return f"unclosed quote for {key}"


def _check_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")


def _check_line(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"line must be int, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"line must be >= 1, got {value}")

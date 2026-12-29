"""Lint ``.env`` file text for duplicate keys, unquoted whitespace and secret-like values.

Public API:

- :func:`parse_env` returns the valid assignments of a ``.env`` text as
  :class:`EnvEntry` records, in file order.
- :func:`lint_env` returns the :class:`EnvIssue` records for the text, sorted by
  ``(line, code, key)``.

Accepted line forms: blank lines, ``#`` comment lines, and ``KEY=value`` or
``export KEY=value`` assignments. Values may be wrapped in matching single or
double quotes (contents are taken literally, no escapes). Unquoted values drop a
trailing `` #comment``. Any other non-blank line is reported as malformed.

Issue codes:

- ``malformed``: the line is not a comment, blank line or valid assignment;
- ``duplicate-key``: a key already assigned earlier in the file (reported on
  every later occurrence);
- ``unquoted-whitespace``: an unquoted value contains whitespace;
- ``secret-value``: a value begins with a known secret prefix or contains a
  private-key header. The value itself is never echoed in issues.

Only the Python standard library is used. Wrong argument types raise
``TypeError``; invalid content raises :class:`EnvLintError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ISSUE_CODES",
    "SECRET_PREFIXES",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "lint_env",
    "parse_env",
]


class EnvLintError(ValueError):
    """Raised when ``.env`` text or a record is invalid."""


ISSUE_CODES: tuple[str, ...] = ("malformed", "duplicate-key", "unquoted-whitespace", "secret-value")

# Values starting with one of these prefixes look like real credentials.
SECRET_PREFIXES: tuple[str, ...] = ("AKIA", "ghp_", "xoxb-", "sk-")
_PRIVATE_KEY_HEADER = "-----BEGIN "

_KEY = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=")
_INLINE_COMMENT = re.compile(r"(?:^|\s)#.*$")
_QUOTES = ("'", '"')


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` assignment. ``line`` is 1-based."""

    line: int
    key: str
    value: str
    quoted: bool

    def __post_init__(self) -> None:
        if type(self.line) is not int or self.line < 1:
            raise EnvLintError("line must be a positive int")
        if type(self.key) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.key):
            raise EnvLintError("key must be a valid environment variable name")
        if type(self.value) is not str:
            raise EnvLintError("value must be a str")
        if type(self.quoted) is not bool:
            raise EnvLintError("quoted must be a bool")


@dataclass(frozen=True)
class EnvIssue:
    """A lint finding. ``key`` is ``None`` for findings not tied to a key."""

    line: int
    code: str
    key: str | None
    message: str

    def __post_init__(self) -> None:
        if type(self.line) is not int or self.line < 1:
            raise EnvLintError("line must be a positive int")
        if type(self.code) is not str or self.code not in ISSUE_CODES:
            raise EnvLintError(f"code must be one of {', '.join(ISSUE_CODES)}")
        if self.key is not None and type(self.key) is not str:
            raise EnvLintError("key must be a str or None")
        if type(self.message) is not str:
            raise EnvLintError("message must be a str")


def _check_text(text: object) -> str:
    if type(text) is not str:
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if "\x00" in text:
        raise EnvLintError("text must not contain NUL characters")
    return text


def _parse_value(rest: str) -> tuple[str, bool] | None:
    """Return ``(value, quoted)`` for the text after ``=``, or ``None`` if malformed."""
    rest = rest.lstrip(" \t")
    if rest[:1] in _QUOTES:
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            return None
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            return None
        return rest[1:end], True
    value = _INLINE_COMMENT.sub("", rest).rstrip()
    return value, False


def _scan(text: str) -> tuple[list[EnvEntry], list[EnvIssue]]:
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY.match(raw.lstrip())
        parsed = _parse_value(raw.lstrip()[match.end() :]) if match else None
        if match is None or parsed is None:
            issues.append(EnvIssue(number, "malformed", None, "line is not a valid KEY=value assignment"))
            continue
        key = match.group(1)
        value, quoted = parsed
        entry = EnvEntry(number, key, value, quoted)
        entries.append(entry)

        if key in seen:
            issues.append(EnvIssue(number, "duplicate-key", key, f"key {key} is assigned more than once"))
        seen.add(key)

        if not quoted and any(ch.isspace() for ch in value):
            issues.append(
                EnvIssue(number, "unquoted-whitespace", key, f"unquoted value for {key} contains whitespace")
            )

        if value.startswith(SECRET_PREFIXES) or _PRIVATE_KEY_HEADER in value:
            issues.append(EnvIssue(number, "secret-value", key, f"value for {key} looks like a secret"))
    return entries, issues


def parse_env(text: str) -> tuple[EnvEntry, ...]:
    """Return the valid assignments in ``text``, in file order.

    Malformed lines are skipped; use :func:`lint_env` to report them.
    Raises ``TypeError`` for a non-str ``text`` and :class:`EnvLintError` for NUL characters.
    """
    entries, _ = _scan(_check_text(text))
    return tuple(entries)


def lint_env(text: str) -> tuple[EnvIssue, ...]:
    """Return the lint issues for ``text``, sorted by ``(line, code, key)``.

    Raises ``TypeError`` for a non-str ``text`` and :class:`EnvLintError` for NUL characters.
    """
    _, issues = _scan(_check_text(text))
    return tuple(sorted(issues, key=lambda i: (i.line, i.code, i.key or "")))

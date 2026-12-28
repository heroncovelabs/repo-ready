"""Lint ``.env`` files for duplicate keys, unquoted whitespace and secrets.

Syntax
------
Lines are split on ``\\n`` (a preceding ``\\r`` is dropped).  Each line is
blank, a comment (first non-blank character ``#``) or an assignment
``KEY=VALUE`` with an optional ``export`` prefix.  Keys must match
``[A-Za-z_][A-Za-z0-9_]*``; whitespace around the key is ignored.  Values are

* single-quoted: taken literally up to the closing ``'``;
* double-quoted: up to the closing unescaped ``"``, decoding the escapes
  ``\\\\``, ``\\"``, ``\\n`` and ``\\t``;
* unquoted: everything after ``=`` up to an inline comment (``#`` preceded by
  whitespace), with surrounding whitespace stripped.

A quoted value must close on the same line and may only be followed by
whitespace or an inline comment.

Checks
------
``malformed``
    The line is not a valid assignment; it yields no entry.
``duplicate_key``
    A key is assigned again; reported on every repeat, naming the first line.
``unquoted_whitespace``
    An unquoted value contains whitespace, including leading or trailing
    whitespace, which shells and loaders treat inconsistently.
``forbidden_value``
    A value matches a secret-like pattern.  The message names the pattern but
    never echoes the value.

Issues are sorted by line, code and message.  Only the Python standard
library is used; results are fully deterministic.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "DEFAULT_FORBIDDEN_PATTERNS",
    "EnvEntry",
    "EnvIssue",
    "EnvLintError",
    "EnvLintResult",
    "lint_env",
    "lint_env_file",
]

DEFAULT_FORBIDDEN_PATTERNS: Mapping[str, str] = MappingProxyType(
    {
        "aws_access_key_id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        "github_token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
        "private_key": r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----",
        "slack_token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_EXPORT_RE = re.compile(r"export\s+")
_INLINE_COMMENT_RE = re.compile(r"\s+#")
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t"}


class EnvLintError(ValueError):
    """Raised for invalid arguments, unreadable files and malformed lines."""


@dataclass(frozen=True)
class EnvEntry:
    """One parsed assignment."""

    key: str
    value: str
    line: int
    quoted: bool


@dataclass(frozen=True)
class EnvIssue:
    """One finding; ``key`` is ``None`` for malformed lines."""

    line: int
    code: str
    message: str
    key: str | None = None


@dataclass(frozen=True)
class EnvLintResult:
    """Parsed entries in file order and issues in sorted order."""

    entries: tuple[EnvEntry, ...]
    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _compile_patterns(
    patterns: Mapping[str, str | re.Pattern[str]] | None,
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if patterns is None:
        patterns = DEFAULT_FORBIDDEN_PATTERNS
    if not isinstance(patterns, Mapping):
        raise TypeError("forbidden_patterns must be a mapping of names to regular expressions")
    compiled = []
    for name, pattern in patterns.items():
        if not isinstance(name, str):
            raise TypeError(f"pattern name must be a string, not {type(name).__name__}")
        if not name.strip():
            raise EnvLintError("pattern name must not be empty")
        if isinstance(pattern, re.Pattern):
            if not isinstance(pattern.pattern, str):
                raise TypeError(f"pattern {name!r} must match text, not bytes")
            compiled.append((name, pattern))
        elif isinstance(pattern, str):
            try:
                compiled.append((name, re.compile(pattern)))
            except re.error as exc:
                raise EnvLintError(f"pattern {name!r} is not a valid regular expression: {exc}") from exc
        else:
            raise TypeError(f"pattern {name!r} must be a string or compiled regex, not {type(pattern).__name__}")
    return tuple(sorted(compiled, key=lambda item: item[0]))


def _split_quoted(text: str) -> tuple[str, str]:
    """Split ``text`` (starting with a quote) into the decoded value and the tail."""
    quote = text[0]
    chars = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if char == "\\" and quote == '"':
            index += 1
            if index == len(text):
                break
            escape = text[index]
            if escape not in _ESCAPES:
                raise EnvLintError(f"unknown escape sequence '\\{escape}'")
            chars.append(_ESCAPES[escape])
        else:
            chars.append(char)
        index += 1
    raise EnvLintError(f"unterminated {quote} quoted value")


def _parse_line(raw: str, line: int) -> tuple[EnvEntry, bool] | None:
    """Return the entry and whether its unquoted value holds whitespace.

    Blank and comment lines return ``None``; malformed lines raise
    :class:`EnvLintError`.
    """
    content = raw.lstrip()
    if not content or content.startswith("#"):
        return None
    export = _EXPORT_RE.match(content)
    if export:
        content = content[export.end() :]
    key, sep, rest = content.partition("=")
    key = key.strip()
    if not sep:
        raise EnvLintError("expected KEY=VALUE")
    if not _KEY_RE.match(key):
        raise EnvLintError(f"invalid key {key!r}")
    value_text = rest.lstrip()
    if value_text[:1] in ("'", '"'):
        value, tail = _split_quoted(value_text)
        if tail.strip() and not _INLINE_COMMENT_RE.match(tail):
            raise EnvLintError(f"unexpected text after quoted value of {key!r}")
        return EnvEntry(key, value, line, quoted=True), False
    comment = _INLINE_COMMENT_RE.search(rest)
    raw_value = rest[: comment.start()] if comment else rest
    has_whitespace = any(char.isspace() for char in raw_value)
    return EnvEntry(key, raw_value.strip(), line, quoted=False), has_whitespace


def lint_env(
    text: str,
    *,
    forbidden_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
) -> EnvLintResult:
    """Parse and lint the contents of a ``.env`` file.

    ``forbidden_patterns`` maps names to regular expressions searched in every
    value; it defaults to :data:`DEFAULT_FORBIDDEN_PATTERNS` and an empty
    mapping disables the check.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, not {type(text).__name__}")
    patterns = _compile_patterns(forbidden_patterns)
    entries: list[EnvEntry] = []
    issues: list[EnvIssue] = []
    first_lines: dict[str, int] = {}
    for line, raw in enumerate(text.split("\n"), start=1):
        try:
            parsed = _parse_line(raw.removesuffix("\r"), line)
        except EnvLintError as exc:
            issues.append(EnvIssue(line, "malformed", str(exc)))
            continue
        if parsed is None:
            continue
        entry, has_whitespace = parsed
        entries.append(entry)
        key = entry.key
        if key in first_lines:
            message = f"duplicate key {key!r} (first defined on line {first_lines[key]})"
            issues.append(EnvIssue(line, "duplicate_key", message, key))
        else:
            first_lines[key] = line
        if has_whitespace:
            message = f"unquoted value of {key!r} contains whitespace; wrap it in quotes"
            issues.append(EnvIssue(line, "unquoted_whitespace", message, key))
        for name, pattern in patterns:
            if pattern.search(entry.value):
                message = f"value of {key!r} matches forbidden pattern {name!r}"
                issues.append(EnvIssue(line, "forbidden_value", message, key))
    issues.sort(key=lambda issue: (issue.line, issue.code, issue.message))
    return EnvLintResult(tuple(entries), tuple(issues))


def lint_env_file(
    path: str | os.PathLike[str],
    *,
    forbidden_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
) -> EnvLintResult:
    """Read ``path`` as UTF-8 and lint it with :func:`lint_env`."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, not {type(path).__name__}")
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise EnvLintError(f"cannot read {os.fspath(path)}: {exc}") from exc
    return lint_env(text, forbidden_patterns=forbidden_patterns)

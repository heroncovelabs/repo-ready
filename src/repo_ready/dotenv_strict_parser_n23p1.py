"""Strict, side-effect free parser for ``.env`` key-value files.

``parse_dotenv`` turns ``.env`` text into an insertion-ordered ``dict`` and
``load_dotenv_file`` does the same for a file on disk.  Neither function ever
reads or writes :data:`os.environ`.

Supported syntax, one assignment per line:

- blank lines and lines whose first non-blank character is ``#`` are ignored;
- ``KEY=value`` with an optional leading ``export`` keyword; keys must match
  ``[A-Za-z_][A-Za-z0-9_]*`` and whitespace around ``=`` is ignored;
- unquoted values are stripped and end at an inline comment, which must be
  introduced by whitespace followed by ``#`` (``a#b`` keeps the ``#``);
- single-quoted values are taken literally, with no escape processing;
- double-quoted values understand the escapes ``\\\\``, ``\\"``, ``\\n``,
  ``\\r`` and ``\\t``;
- after a closing quote only whitespace or an inline comment may follow.

Anything else (missing ``=``, invalid keys, unterminated quotes, unknown
escapes, stray quote characters in unquoted values, trailing text after a
quoted value, duplicate keys) raises :class:`DotenvParseError` carrying the
1-based line number.  Variable interpolation and multi-line values are not
supported.
"""

from __future__ import annotations

import re
from pathlib import Path

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ASSIGNMENT_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]*)\s*=(?P<value>.*)$")
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOUBLE_QUOTE_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}


class DotenvParseError(ValueError):
    """Raised when ``.env`` content violates the strict syntax."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number
        self.reason = message


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``.env`` *text* into a ``dict`` ordered by first appearance.

    Raises :class:`TypeError` when *text* is not a ``str`` and
    :class:`DotenvParseError` on any syntax error or duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if text.startswith(_BOM):
        text = text[len(_BOM) :]

    values: dict[str, str] = {}
    first_seen: dict[str, int] = {}
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = _parse_line(line, line_number)
        if key in first_seen:
            raise DotenvParseError(
                line_number,
                f"duplicate key {key!r} (first defined on line {first_seen[key]})",
            )
        first_seen[key] = line_number
        values[key] = value
    return values


def load_dotenv_file(path: str | Path) -> dict[str, str]:
    """Read the UTF-8 ``.env`` file at *path* and parse it with :func:`parse_dotenv`."""
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be str or Path, not {type(path).__name__}")
    return parse_dotenv(Path(path).read_text(encoding="utf-8"))


def _parse_line(line: str, line_number: int) -> tuple[str, str]:
    match = _ASSIGNMENT_RE.match(line)
    if match is None:
        raise DotenvParseError(line_number, "expected KEY=VALUE")
    key = match.group("key")
    if not _KEY_RE.match(key):
        raise DotenvParseError(line_number, f"invalid key {key!r}")
    # Leading whitespace is kept so that "KEY= # comment" yields an empty value.
    raw_value = match.group("value")
    stripped = raw_value.lstrip()
    if stripped.startswith("'"):
        return key, _parse_single_quoted(stripped, line_number)
    if stripped.startswith('"'):
        return key, _parse_double_quoted(stripped, line_number)
    return key, _parse_unquoted(raw_value, line_number)


def _parse_single_quoted(raw_value: str, line_number: int) -> str:
    end = raw_value.find("'", 1)
    if end == -1:
        raise DotenvParseError(line_number, "unterminated single-quoted value")
    _check_after_quote(raw_value[end + 1 :], line_number)
    return raw_value[1:end]


def _parse_double_quoted(raw_value: str, line_number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(raw_value):
        char = raw_value[index]
        if char == '"':
            _check_after_quote(raw_value[index + 1 :], line_number)
            return "".join(chars)
        if char == "\\":
            if index + 1 >= len(raw_value):
                break
            escaped = raw_value[index + 1]
            if escaped not in _DOUBLE_QUOTE_ESCAPES:
                raise DotenvParseError(line_number, f"unknown escape sequence '\\{escaped}'")
            chars.append(_DOUBLE_QUOTE_ESCAPES[escaped])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise DotenvParseError(line_number, "unterminated double-quoted value")


def _parse_unquoted(raw_value: str, line_number: int) -> str:
    comment = re.search(r"\s#", raw_value)
    value = raw_value[: comment.start()] if comment else raw_value
    value = value.strip()
    if "'" in value or '"' in value:
        raise DotenvParseError(line_number, "quote character in unquoted value")
    return value


def _check_after_quote(rest: str, line_number: int) -> None:
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise DotenvParseError(line_number, f"unexpected text after closing quote: {rest!r}")

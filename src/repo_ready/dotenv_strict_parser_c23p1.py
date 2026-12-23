"""Strict, side-effect-free parser for ``.env`` key-value files.

``parse_dotenv`` turns ``.env`` text into an insertion-ordered ``dict`` and
``load_dotenv_file`` does the same for a file on disk.  Neither ever reads or
writes :data:`os.environ`.

Supported syntax, one assignment per line:

- blank lines and lines whose first non-blank character is ``#`` are ignored;
- ``KEY=value`` with an optional ``export`` prefix; keys match
  ``[A-Za-z_][A-Za-z0-9_]*`` and whitespace around ``=`` is ignored;
- unquoted values end at an inline comment (``#`` preceded by whitespace) and
  are stripped of surrounding whitespace;
- single-quoted values are taken literally, with no escape processing;
- double-quoted values support the escapes ``\\\\``, ``\\"``, ``\\n``,
  ``\\r``, ``\\t`` and ``\\$``;
- after a closing quote only whitespace and an optional ``#`` comment may
  follow.

Anything else is rejected with :class:`DotenvParseError`, which carries the
1-based line number: malformed lines, invalid keys, unterminated quotes,
unknown escapes, trailing garbage and duplicate keys.
"""

from __future__ import annotations

import re
from pathlib import Path

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ASSIGNMENT_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TRAILER_RE = re.compile(r"^\s*(?:#.*)?$")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_DOUBLE_QUOTE_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t", "$": "$"}


class DotenvParseError(ValueError):
    """Raised when ``.env`` content violates the strict syntax."""

    def __init__(self, line_number: int, message: str) -> None:
        super().__init__(f"line {line_number}: {message}")
        self.line_number = line_number


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``.env`` *text* into a ``dict`` ordered by first appearance.

    Raises :class:`TypeError` if *text* is not a ``str`` and
    :class:`DotenvParseError` on any syntax error or duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if text.startswith(_BOM):
        text = text[len(_BOM) :]

    result: dict[str, str] = {}
    first_seen: dict[str, int] = {}
    for line_number, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.removesuffix("\r")
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.match(stripped)
        if match is None:
            raise DotenvParseError(line_number, "expected KEY=value with a valid key")
        key, raw_value = match.groups()
        if key in first_seen:
            raise DotenvParseError(
                line_number, f"duplicate key {key!r} (first defined on line {first_seen[key]})"
            )
        result[key] = _parse_value(raw_value, line_number)
        first_seen[key] = line_number
    return result


def load_dotenv_file(path: Path | str, encoding: str = "utf-8") -> dict[str, str]:
    """Read *path* and parse it with :func:`parse_dotenv`.

    Raises :class:`TypeError` if *path* is not a :class:`~pathlib.Path` or
    ``str``; I/O and decoding errors propagate unchanged.
    """
    if not isinstance(path, (Path, str)):
        raise TypeError(f"path must be Path or str, not {type(path).__name__}")
    return parse_dotenv(Path(path).read_text(encoding=encoding))


def _parse_value(raw_value: str, line_number: int) -> str:
    value = raw_value.lstrip()
    if value.startswith("'"):
        end = value.find("'", 1)
        if end == -1:
            raise DotenvParseError(line_number, "unterminated single-quoted value")
        _check_trailer(value[end + 1 :], line_number)
        return value[1:end]
    if value.startswith('"'):
        return _parse_double_quoted(value, line_number)
    # Keep the leading whitespace so that ``KEY= # note`` counts as a comment.
    return _strip_inline_comment(raw_value)


def _parse_double_quoted(raw_value: str, line_number: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(raw_value):
        char = raw_value[index]
        if char == '"':
            _check_trailer(raw_value[index + 1 :], line_number)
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


def _check_trailer(trailer: str, line_number: int) -> None:
    if not _TRAILER_RE.match(trailer):
        raise DotenvParseError(line_number, "unexpected characters after closing quote")


def _strip_inline_comment(raw_value: str) -> str:
    match = _INLINE_COMMENT_RE.search(raw_value)
    if match is not None:
        raw_value = raw_value[: match.start()]
    return raw_value.strip()

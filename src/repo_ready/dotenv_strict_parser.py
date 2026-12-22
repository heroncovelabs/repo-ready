"""Strict parser for ``.env`` style key-value files.

Grammar, one assignment per line:

- blank lines and lines whose first non-blank character is ``#`` are skipped;
- an assignment is ``KEY=value`` with an optional ``export`` prefix and optional
  whitespace around ``=``; ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``;
- a value wrapped in single quotes is taken literally (no escapes);
- a value wrapped in double quotes supports the escapes ``\\\\``, ``\\"``,
  ``\\n``, ``\\r`` and ``\\t``; any other backslash escape is rejected;
- an unquoted value ends at an inline `` #`` comment and is right-stripped;
- text after a closing quote may only be whitespace or a ``#`` comment;
- a key may be assigned only once. A repeated key is an error, not an override.

Every malformed input raises :class:`DotenvError` carrying the 1-based line
number. Parsing never reads or writes ``os.environ``; :func:`with_dotenv_values`
returns a new mapping instead. Only the Python standard library is used and the
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

__all__ = ["DotenvError", "load_dotenv_file", "parse_dotenv", "with_dotenv_values"]

_ASSIGNMENT = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*(.*)$")
_INLINE_COMMENT = re.compile(r"(?:^|\s+)#.*$")
_DOUBLE_QUOTE_ESCAPES: dict[str, str] = {"\\": "\\", '"': '"', "n": "\n", "r": "\r", "t": "\t"}


class DotenvError(ValueError):
    """Raised for malformed dotenv input; ``line`` is the 1-based line number."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


def _check_trailer(rest: str, line: int) -> None:
    stripped = rest.strip()
    if stripped and not stripped.startswith("#"):
        raise DotenvError(line, "unexpected text after closing quote")


def _parse_single_quoted(raw: str, line: int) -> str:
    end = raw.find("'", 1)
    if end == -1:
        raise DotenvError(line, "unterminated single-quoted value")
    _check_trailer(raw[end + 1 :], line)
    return raw[1:end]


def _parse_double_quoted(raw: str, line: int) -> str:
    chars: list[str] = []
    index = 1
    while index < len(raw):
        char = raw[index]
        if char == '"':
            _check_trailer(raw[index + 1 :], line)
            return "".join(chars)
        if char == "\\":
            index += 1
            if index >= len(raw):
                break
            escaped = _DOUBLE_QUOTE_ESCAPES.get(raw[index])
            if escaped is None:
                raise DotenvError(line, f"invalid escape sequence '\\{raw[index]}'")
            chars.append(escaped)
        else:
            chars.append(char)
        index += 1
    raise DotenvError(line, "unterminated double-quoted value")


def _parse_value(raw: str, line: int) -> str:
    if not raw:
        return ""
    if raw[0] == "'":
        return _parse_single_quoted(raw, line)
    if raw[0] == '"':
        return _parse_double_quoted(raw, line)
    return _INLINE_COMMENT.sub("", raw).rstrip()


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse dotenv ``text`` into ``KEY -> value`` pairs in file order.

    Raises :class:`DotenvError` on an invalid line, an unterminated or badly
    closed quote, an invalid escape, or a repeated key.
    """
    values: dict[str, str] = {}
    first_line: dict[str, int] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise DotenvError(number, "not a valid KEY=value assignment")
        key, raw_value = match.group(1), match.group(2)
        if key in values:
            raise DotenvError(number, f"duplicate key {key!r} (first defined on line {first_line[key]})")
        values[key] = _parse_value(raw_value, number)
        first_line[key] = number
    return values


def load_dotenv_file(path: str | Path) -> dict[str, str]:
    """Read ``path`` as UTF-8 and return :func:`parse_dotenv` of its contents."""
    return parse_dotenv(Path(path).read_text(encoding="utf-8"))


def with_dotenv_values(
    environ: Mapping[str, str], values: Mapping[str, str], *, override: bool = False
) -> dict[str, str]:
    """Return a new dict: a copy of ``environ`` with ``values`` merged in.

    Existing keys keep their value unless ``override`` is true. Neither argument
    is modified, and ``os.environ`` is never touched.
    """
    merged = dict(environ)
    for key, value in values.items():
        if override or key not in merged:
            merged[key] = value
    return merged

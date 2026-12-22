"""Encode and decode TSV rows using backslash escapes.

Fields are joined with a single tab and rows are terminated by ``\\n``.  Field
content that would otherwise break that framing is escaped:

========  ==========
raw       escaped
========  ==========
``\\``    ``\\\\``
tab       ``\\t``
newline   ``\\n``
CR        ``\\r``
========  ==========

Empty fields are preserved: ``["", "a", ""]`` encodes to ``"\\ta\\t"`` and
decodes back to the same three fields.  Because a zero-field row would be
indistinguishable from a row holding one empty field, rows must contain at
least one field.  Decoding is strict: unknown escapes, a dangling trailing
backslash and raw newlines inside a row raise :class:`TsvEscapeError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    "\t": "\\t",
    "\n": "\\n",
    "\r": "\\r",
}
_UNESCAPES: dict[str, str] = {
    "\\": "\\",
    "t": "\t",
    "n": "\n",
    "r": "\r",
}


class TsvEscapeError(ValueError):
    """Raised for invalid fields, rows or escape sequences."""


def escape_field(value: str) -> str:
    """Return ``value`` with backslashes, tabs, newlines and CRs escaped."""
    if not isinstance(value, str):
        raise TsvEscapeError(f"field must be str, got {type(value).__name__}")
    return "".join(_ESCAPES.get(char, char) for char in value)


def unescape_field(text: str) -> str:
    """Reverse :func:`escape_field`, rejecting malformed input."""
    if not isinstance(text, str):
        raise TsvEscapeError(f"field must be str, got {type(text).__name__}")
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in "\t\n\r":
            raise TsvEscapeError(f"unescaped control character {char!r} at index {index}")
        if char != "\\":
            out.append(char)
            index += 1
            continue
        if index + 1 >= length:
            raise TsvEscapeError(f"dangling backslash at index {index}")
        code = text[index + 1]
        if code not in _UNESCAPES:
            raise TsvEscapeError(f"unknown escape sequence '\\{code}' at index {index}")
        out.append(_UNESCAPES[code])
        index += 2
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Encode ``fields`` as one tab-separated line without a line terminator."""
    if isinstance(fields, str) or not isinstance(fields, Sequence):
        raise TsvEscapeError("row must be a sequence of str fields")
    if not fields:
        raise TsvEscapeError("row must contain at least one field")
    return "\t".join(escape_field(field) for field in fields)


def decode_row(line: str) -> list[str]:
    """Decode one encoded line (without terminator) into its fields."""
    if not isinstance(line, str):
        raise TsvEscapeError(f"line must be str, got {type(line).__name__}")
    return [unescape_field(part) for part in line.split("\t")]


def encode_rows(rows: Iterable[Sequence[str]]) -> str:
    """Encode ``rows`` as TSV text, terminating every row with ``\\n``."""
    return "".join(encode_row(row) + "\n" for row in rows)


def decode_rows(text: str) -> list[list[str]]:
    """Decode TSV text produced by :func:`encode_rows`.

    A missing final newline is tolerated; empty text yields no rows.
    """
    if not isinstance(text, str):
        raise TsvEscapeError(f"text must be str, got {type(text).__name__}")
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [decode_row(line) for line in lines]

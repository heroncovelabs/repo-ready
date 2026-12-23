"""Encode and decode TSV rows with backslash escapes.

Escapes: tab -> ``\\t``, newline -> ``\\n``, backslash -> ``\\\\``.
Empty fields are preserved: a row with N fields has N-1 tab separators.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence


class TsvEscapeError(ValueError):
    """Raised for invalid TSV codec input."""


_ENCODE = {"\\": "\\\\", "\t": "\\t", "\n": "\\n"}
_DECODE = {"\\": "\\", "t": "\t", "n": "\n"}


def escape_field(field: str) -> str:
    """Escape one field."""
    if not isinstance(field, str):
        raise TsvEscapeError("field must be str, got %s" % type(field).__name__)
    return "".join(_ENCODE.get(ch, ch) for ch in field)


def unescape_field(text: str) -> str:
    """Reverse :func:`escape_field`; raise on raw tab/newline or bad escapes."""
    if not isinstance(text, str):
        raise TsvEscapeError("text must be str, got %s" % type(text).__name__)
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("\t", "\n"):
            raise TsvEscapeError("unescaped control character at index %d" % i)
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            raise TsvEscapeError("dangling backslash at end of field")
        nxt = text[i + 1]
        if nxt not in _DECODE:
            raise TsvEscapeError("invalid escape sequence '\\%s'" % nxt)
        out.append(_DECODE[nxt])
        i += 2
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Encode fields into one TSV line (no trailing newline)."""
    if isinstance(fields, (str, bytes)):
        raise TsvEscapeError("fields must be a sequence of str, not a string")
    return "\t".join(escape_field(f) for f in fields)


def decode_row(line: str) -> List[str]:
    """Decode one TSV line into fields. An empty line is one empty field."""
    if not isinstance(line, str):
        raise TsvEscapeError("line must be str, got %s" % type(line).__name__)
    return [unescape_field(part) for part in line.split("\t")]


def encode_rows(rows: Iterable[Sequence[str]]) -> str:
    """Encode rows; each row is terminated by a newline."""
    return "".join(encode_row(r) + "\n" for r in rows)


def decode_rows(text: str) -> List[List[str]]:
    """Decode newline-terminated rows. Missing final newline is an error."""
    if not isinstance(text, str):
        raise TsvEscapeError("text must be str, got %s" % type(text).__name__)
    if text == "":
        return []
    if not text.endswith("\n"):
        raise TsvEscapeError("text must end with a newline")
    return [decode_row(line) for line in text[:-1].split("\n")]

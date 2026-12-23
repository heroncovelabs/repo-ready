"""Encode and decode TSV rows with backslash escapes.

Escaping rules for a single field:

* ``\\`` (literal backslash) -> ``\\\\``
* TAB -> ``\\t``
* LF  -> ``\\n``

A row is a sequence of fields joined by TAB. Empty fields are preserved:
``["a", "", "b"]`` encodes to ``"a\\t\\tb"`` and decodes back to the same list.
Decoding rejects raw newlines (they must be escaped) and any backslash that is
not followed by ``\\``, ``t`` or ``n``.
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["TsvEscapeError", "escape_field", "unescape_field", "encode_row", "decode_row"]

_FIELD_SEPARATOR = "\t"
_ESCAPE_CHAR = "\\"

_ESCAPE_MAP = {
    "\\": "\\\\",
    "\t": "\\t",
    "\n": "\\n",
}

_UNESCAPE_MAP = {
    "\\": "\\",
    "t": "\t",
    "n": "\n",
}


class TsvEscapeError(ValueError):
    """Raised when a field or row cannot be encoded or decoded."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def escape_field(value: str) -> str:
    """Escape backslashes, tabs and newlines in a single field."""
    text = _require_str(value, "value")
    out: list[str] = []
    for ch in text:
        out.append(_ESCAPE_MAP.get(ch, ch))
    return "".join(out)


def unescape_field(value: str) -> str:
    """Reverse :func:`escape_field`.

    Raises :class:`TsvEscapeError` on a trailing lone backslash or on an
    unknown escape sequence.
    """
    text = _require_str(value, "value")
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == _ESCAPE_CHAR:
            if i + 1 >= n:
                raise TsvEscapeError(f"trailing backslash at position {i}")
            nxt = text[i + 1]
            if nxt not in _UNESCAPE_MAP:
                raise TsvEscapeError(f"invalid escape '\\{nxt}' at position {i}")
            out.append(_UNESCAPE_MAP[nxt])
            i += 2
        else:
            if ch == "\t" or ch == "\n":
                raise TsvEscapeError(f"unescaped control character at position {i}")
            out.append(ch)
            i += 1
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Encode a sequence of fields as one TSV line (without trailing newline).

    At least one field is required so that the row can be decoded back
    unambiguously.
    """
    if isinstance(fields, str) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of str")
    if len(fields) == 0:
        raise TsvEscapeError("row must contain at least one field")
    encoded: list[str] = []
    for index, field in enumerate(fields):
        if not isinstance(field, str):
            raise TypeError(f"field {index} must be str, got {type(field).__name__}")
        encoded.append(escape_field(field))
    return _FIELD_SEPARATOR.join(encoded)


def decode_row(line: str) -> list[str]:
    """Decode one TSV line into its list of fields.

    An empty line decodes to ``[""]`` (one empty field). Raw newline characters
    are rejected because they must have been escaped.
    """
    text = _require_str(line, "line")
    if "\n" in text:
        raise TsvEscapeError("raw newline inside row; newlines must be escaped")
    return [unescape_field(part) for part in text.split(_FIELD_SEPARATOR)]

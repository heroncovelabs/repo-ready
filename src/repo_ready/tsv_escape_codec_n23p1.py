"""Encode and decode TSV rows with backslash escapes.

Each field is escaped so that it never contains a raw tab, newline or carriage
return, which keeps one row on one line and fields separated by tabs:

- ``\\`` (literal backslash) becomes ``\\\\``;
- tab becomes ``\\t``;
- newline (LF) becomes ``\\n``;
- carriage return (CR) becomes ``\\r``.

Empty fields are kept as empty strings, so ``["a", "", "b"]`` round-trips to
``"a\\t\\tb"`` and back. A row must have at least one field; an empty row would
be indistinguishable from a single empty field, so :func:`encode_row` rejects
it. :func:`decode_row` raises :class:`ValueError` for an unknown escape, a
trailing lone backslash, or a raw line break inside the row.

Pure standard library and deterministic.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "FIELD_SEPARATOR",
    "decode_field",
    "decode_row",
    "encode_field",
    "encode_row",
]

FIELD_SEPARATOR = "\t"

_ENCODE_MAP = {
    "\\": "\\\\",
    "\t": "\\t",
    "\n": "\\n",
    "\r": "\\r",
}

_DECODE_MAP = {
    "\\": "\\",
    "t": "\t",
    "n": "\n",
    "r": "\r",
}


def encode_field(value: str) -> str:
    """Escape one field so it contains no raw tab, LF or CR.

    Raises :class:`TypeError` when ``value`` is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f"field must be a str, got {type(value).__name__}")
    return "".join(_ENCODE_MAP.get(ch, ch) for ch in value)


def decode_field(text: str) -> str:
    """Reverse :func:`encode_field`.

    Raises :class:`TypeError` when ``text`` is not a string, and
    :class:`ValueError` for an unknown escape sequence or a trailing lone
    backslash.
    """
    if not isinstance(text, str):
        raise TypeError(f"encoded field must be a str, got {type(text).__name__}")
    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= length:
            raise ValueError(f"trailing backslash in encoded field: {text!r}")
        code = text[i + 1]
        if code not in _DECODE_MAP:
            raise ValueError(f"unknown escape '\\{code}' in encoded field: {text!r}")
        out.append(_DECODE_MAP[code])
        i += 2
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Join ``fields`` into one escaped TSV row (no trailing newline).

    Raises :class:`TypeError` when ``fields`` is not a sequence of strings and
    :class:`ValueError` when it is empty.
    """
    if isinstance(fields, str) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of str")
    if len(fields) == 0:
        raise ValueError("a row must have at least one field")
    return FIELD_SEPARATOR.join(encode_field(field) for field in fields)


def decode_row(line: str) -> list[str]:
    """Split an encoded TSV row into its decoded fields.

    An empty line yields ``[""]`` (one empty field). Raises :class:`TypeError`
    when ``line`` is not a string and :class:`ValueError` when it contains a
    raw LF or CR, or a malformed escape.
    """
    if not isinstance(line, str):
        raise TypeError(f"row must be a str, got {type(line).__name__}")
    if "\n" in line or "\r" in line:
        raise ValueError("row must not contain raw line breaks")
    return [decode_field(part) for part in line.split(FIELD_SEPARATOR)]

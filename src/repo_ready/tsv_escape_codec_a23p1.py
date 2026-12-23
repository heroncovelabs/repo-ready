"""Encode and decode TSV rows with backslash escapes.

Pure standard library.  A field is escaped so that it never contains a raw
tab, carriage return or newline:

- ``\\`` (backslash) becomes ``\\\\``;
- tab becomes ``\\t``, carriage return ``\\r``, newline ``\\n``.

A row is the escaped fields joined with a single tab.  Empty fields are kept:
``["a", "", "b"]`` encodes to ``"a\\t\\tb"`` and decodes back to the same three
fields, and a row of two empty fields is a single tab.  Decoding the empty
string yields one empty field, because it is the encoding of ``[""]``.

Malformed input raises :class:`ValueError`; non-string input raises
:class:`TypeError`; encoding an empty row raises :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "decode_field",
    "decode_row",
    "encode_field",
    "encode_row",
]

_FIELD_SEPARATOR = "\t"

_ENCODE_MAP = {
    "\\": "\\\\",
    "\t": "\\t",
    "\r": "\\r",
    "\n": "\\n",
}

_DECODE_MAP = {
    "\\": "\\",
    "t": "\t",
    "r": "\r",
    "n": "\n",
}


def encode_field(value: str) -> str:
    """Return ``value`` with backslashes, tabs, CRs and newlines escaped.

    Raises :class:`TypeError` when ``value`` is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f"field must be a str, got {type(value).__name__}")
    return "".join(_ENCODE_MAP.get(ch, ch) for ch in value)


def decode_field(text: str) -> str:
    """Return the original field for an escaped ``text``.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` when it contains a raw tab, carriage return or
    newline, an unknown escape sequence, or a trailing lone backslash.
    """
    if not isinstance(text, str):
        raise TypeError(f"encoded field must be a str, got {type(text).__name__}")
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in ("\t", "\r", "\n"):
            raise ValueError(f"raw control character {ch!r} at index {i} in encoded field")
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= len(text):
            raise ValueError(f"trailing backslash at index {i} in encoded field")
        code = text[i + 1]
        if code not in _DECODE_MAP:
            raise ValueError(f"unknown escape '\\{code}' at index {i} in encoded field")
        out.append(_DECODE_MAP[code])
        i += 2
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Encode ``fields`` as one TSV line without a line terminator.

    Raises :class:`ValueError` for an empty sequence and :class:`TypeError`
    when ``fields`` is not a sequence of strings.
    """
    if isinstance(fields, str) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of str")
    if len(fields) == 0:
        raise ValueError("cannot encode an empty row")
    return _FIELD_SEPARATOR.join(encode_field(f) for f in fields)


def decode_row(line: str) -> list[str]:
    """Split an encoded TSV ``line`` into its original fields.

    Empty fields are preserved, so ``""`` decodes to ``[""]`` and ``"\\t"``
    decodes to ``["", ""]``.  Raises :class:`TypeError` for non-string input
    and :class:`ValueError` for malformed escapes or raw line terminators.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    return [decode_field(part) for part in line.split(_FIELD_SEPARATOR)]

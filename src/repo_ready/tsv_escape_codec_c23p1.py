"""Encode and decode TSV rows with backslash escapes.

Each field is escaped so that it never contains a raw tab, carriage return or
line feed, which keeps one row on one line:

* ``\\`` becomes ``\\\\``
* TAB becomes ``\\t``
* LF becomes ``\\n``
* CR becomes ``\\r``

Fields are joined with a raw TAB.  Empty fields are kept as empty strings, so
``["a", "", "b"]`` encodes to ``"a\\t\\tb"`` and decodes back to the same list.

Decoding is strict: a dangling backslash or an unknown escape sequence raises
:class:`ValueError`, and a raw CR or LF inside a row raises :class:`ValueError`.
Non-string inputs raise :class:`TypeError`.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["decode_field", "decode_row", "encode_field", "encode_row"]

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


def _require_str(value: object, name: str) -> str:
    """Return ``value`` if it is a ``str``; otherwise raise :class:`TypeError`."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def encode_field(value: str) -> str:
    """Escape backslashes, TABs, LFs and CRs in a single field."""
    _require_str(value, "value")
    return "".join(_ENCODE_MAP.get(ch, ch) for ch in value)


def decode_field(text: str) -> str:
    """Reverse :func:`encode_field` for a single escaped field.

    Raises :class:`ValueError` for a dangling backslash, an unknown escape
    sequence, or a raw TAB, CR or LF, which an encoded field never contains.
    """
    _require_str(text, "text")
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("\t", "\n", "\r"):
            raise ValueError(f"raw control character {ch!r} at index {i} is not allowed")
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            raise ValueError(f"dangling backslash at index {i}")
        code = text[i + 1]
        if code not in _DECODE_MAP:
            raise ValueError(f"unknown escape sequence '\\{code}' at index {i}")
        out.append(_DECODE_MAP[code])
        i += 2
    return "".join(out)


def encode_row(fields: Sequence[str]) -> str:
    """Encode each field and join them with a raw TAB.

    An empty sequence encodes to ``""``, which decodes back to ``[""]``.
    """
    if isinstance(fields, str):
        raise TypeError("fields must be a sequence of str, not str")
    encoded = []
    for index, field in enumerate(fields):
        _require_str(field, f"fields[{index}]")
        encoded.append(encode_field(field))
    return "\t".join(encoded)


def decode_row(line: str) -> list[str]:
    """Split an encoded row on raw TABs and decode every field.

    The row must not include a trailing newline. Empty fields are preserved,
    so an empty line decodes to ``[""]``.
    """
    _require_str(line, "line")
    return [decode_field(part) for part in line.split("\t")]

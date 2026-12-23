"""Encode and decode TSV rows with backslash escapes.

Fields are separated by a tab and rows are terminated by a newline.  Inside a
field, three characters are written as two-character escapes:

=============  ==========
Character      Encoded as
=============  ==========
tab            ``\\t``
newline        ``\\n``
backslash      ``\\\\``
=============  ==========

Every other character, including a carriage return, is ordinary field data and
is passed through unchanged.

Empty fields are always preserved: an empty line is a row holding one empty
field.  A row with no fields therefore has no representation and is rejected.

Decoding is strict.  An unknown escape, a backslash at the end of a field, or
(for a single row) an unescaped newline raises :class:`TsvDecodeError`.

Only the Python standard library is used; results are fully deterministic.
"""

from collections.abc import Sequence

__all__ = ["TsvDecodeError", "decode_row", "decode_rows", "encode_row", "encode_rows"]

_ENCODE_TABLE = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n"})
_ESCAPES = {"\\": "\\", "t": "\t", "n": "\n"}


class TsvDecodeError(ValueError):
    """Raised for malformed TSV input.

    Attributes:
        line: 1-based line number of the offending character.
        column: 1-based character column of the offending character.
    """

    def __init__(self, message: str, line: int, column: int) -> None:
        super().__init__(f"{message} at line {line}, column {column}")
        self.line = line
        self.column = column


def _require_sequence(value: object, name: str) -> None:
    """Raise ``TypeError`` unless ``value`` is a non-string sequence."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence, got {type(value).__name__}")


def _require_text(value: object, name: str) -> None:
    """Raise ``TypeError`` unless ``value`` is a ``str``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")


def encode_row(fields: Sequence[str]) -> str:
    """Encode one row as a TSV line without a trailing newline.

    Args:
        fields: Non-empty sequence of field strings, such as a list or tuple.

    Returns:
        The escaped fields joined by tabs.

    Raises:
        TypeError: If ``fields`` is not a non-string sequence or a field is not
            a ``str``.
        ValueError: If ``fields`` is empty.
    """
    _require_sequence(fields, "fields")
    if not fields:
        raise ValueError("a row must have at least one field")
    for index, value in enumerate(fields):
        _require_text(value, f"field {index}")
    return "\t".join(value.translate(_ENCODE_TABLE) for value in fields)


def encode_rows(rows: Sequence[Sequence[str]]) -> str:
    """Encode rows as TSV text, terminating every row with a newline.

    Args:
        rows: Sequence of rows accepted by :func:`encode_row`.  Rows may have
            differing numbers of fields.

    Returns:
        The encoded text; ``""`` when there are no rows.

    Raises:
        TypeError: If ``rows`` or a row is not a non-string sequence, or a
            field is not a ``str``.
        ValueError: If a row is empty.
    """
    _require_sequence(rows, "rows")
    return "".join(f"{encode_row(row)}\n" for row in rows)


def _decode_field(field: str, line: int, column: int) -> str:
    """Unescape ``field``, which starts at ``column`` of ``line``."""
    parts: list[str] = []
    start = 0
    while (index := field.find("\\", start)) != -1:
        code = field[index + 1 : index + 2]
        if not code:
            raise TsvDecodeError("incomplete escape", line, column + index)
        if code not in _ESCAPES:
            raise TsvDecodeError(f"unknown escape {code!r}", line, column + index)
        parts.append(field[start:index])
        parts.append(_ESCAPES[code])
        start = index + 2
    parts.append(field[start:])
    return "".join(parts)


def _decode_line(text: str, line: int) -> list[str]:
    """Decode one newline-free TSV line, reporting errors against ``line``."""
    fields: list[str] = []
    column = 1
    for raw in text.split("\t"):
        fields.append(_decode_field(raw, line, column))
        column += len(raw) + 1
    return fields


def decode_row(text: str) -> list[str]:
    """Decode one TSV line that has no trailing newline.

    Args:
        text: The encoded row.

    Returns:
        The decoded fields; ``[""]`` for an empty string.

    Raises:
        TypeError: If ``text`` is not a ``str``.
        TsvDecodeError: If ``text`` holds an unescaped newline or an invalid
            escape.
    """
    _require_text(text, "text")
    newline = text.find("\n")
    if newline != -1:
        raise TsvDecodeError("unescaped newline", 1, newline + 1)
    return _decode_line(text, 1)


def decode_rows(text: str) -> list[list[str]]:
    """Decode TSV text holding any number of newline-terminated rows.

    The newline after the last row is optional.

    Args:
        text: The encoded rows.

    Returns:
        One list of fields per row; ``[]`` for an empty string.

    Raises:
        TypeError: If ``text`` is not a ``str``.
        TsvDecodeError: If a row holds an invalid escape.
    """
    _require_text(text, "text")
    if not text:
        return []
    lines = text.removesuffix("\n").split("\n")
    return [_decode_line(line, number) for number, line in enumerate(lines, start=1)]

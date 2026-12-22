"""Chunk tabular records into byte-bounded batches for PostgreSQL ``COPY``.

Pure standard library.  :func:`iter_copy_batches` encodes each record as one
line of PostgreSQL's text ``COPY ... FROM STDIN`` format and greedily packs
whole lines into batches whose payload never exceeds ``max_batch_bytes``::

    rows = [("1", "alpha"), ("2", None)]
    for batch in iter_copy_batches(rows, max_batch_bytes=64):
        cursor.copy_expert("COPY t FROM STDIN", io.BytesIO(batch.payload))

Encoding rules (text format):

- ``None`` is written as the null marker (``\\N`` by default), unescaped.
- ``str`` is UTF-8 encoded after escaping backslash, ``\\b``, ``\\f``,
  ``\\n``, ``\\r``, ``\\t``, ``\\v`` and the delimiter with a backslash.
- ``bool`` is written as ``t`` / ``f`` and ``int`` in decimal.
- ``float`` uses :func:`repr`; NaN and infinities use PostgreSQL's
  ``NaN`` / ``Infinity`` / ``-Infinity`` spellings.

PostgreSQL text columns cannot hold NUL bytes, so any ``"\\x00"`` in a value,
the delimiter or the null marker is rejected with :class:`ValueError` rather
than silently stripped.  Records must be non-empty sequences of equal width,
and a single encoded record larger than ``max_batch_bytes`` is an error, not
an oversized batch.  Batches are produced lazily, so an invalid record raises
when iteration reaches it; invalid options raise as soon as
:func:`iter_copy_batches` is called.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

__all__ = [
    "CopyBatch",
    "CopyValue",
    "encode_copy_row",
    "iter_copy_batches",
]

CopyValue = str | int | float | bool | None

_NUL = "\x00"
_ESCAPES = {
    "\\": "\\\\",
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\v": "\\v",
}
# Characters PostgreSQL forbids as a text-format delimiter because they clash
# with backslash escape sequences or line endings.
_FORBIDDEN_DELIMITERS = frozenset("\\\r\n" + _NUL + ".abcdefghijklmnopqrstuvwxyz0123456789")


@dataclass(frozen=True)
class CopyBatch:
    """One ``COPY FROM STDIN`` payload holding whole encoded records."""

    index: int
    first_row: int
    row_count: int
    payload: bytes

    @property
    def byte_size(self) -> int:
        return len(self.payload)


def _validate_options(delimiter: str, null: str) -> None:
    if not isinstance(delimiter, str) or len(delimiter) != 1 or not delimiter.isascii():
        raise ValueError("delimiter must be a single ASCII character")
    if delimiter in _FORBIDDEN_DELIMITERS:
        raise ValueError(f"delimiter {delimiter!r} is not allowed in COPY text format")
    if not isinstance(null, str):
        raise TypeError("null marker must be a str")
    if _NUL in null:
        raise ValueError("null marker must not contain NUL bytes")
    if "\r" in null or "\n" in null:
        raise ValueError("null marker must not contain line breaks")
    if delimiter in null:
        raise ValueError("null marker must not contain the delimiter")


def _format_value(value: CopyValue, delimiter: str, null: str, row: int, column: int) -> str:
    if value is None:
        return null
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return repr(value)
    if not isinstance(value, str):
        raise TypeError(
            f"row {row}, column {column}: unsupported value type {type(value).__name__}"
        )
    if _NUL in value:
        raise ValueError(f"row {row}, column {column}: NUL bytes are not allowed")
    return "".join(
        _ESCAPES.get(char) or ("\\" + char if char == delimiter else char) for char in value
    )


def encode_copy_row(
    values: Sequence[CopyValue],
    *,
    delimiter: str = "\t",
    null: str = "\\N",
    row: int = 0,
) -> bytes:
    """Encode one record as a newline-terminated ``COPY`` text-format line.

    ``row`` only labels error messages.  Raises :class:`ValueError` for NUL
    bytes, an empty record or invalid options, and :class:`TypeError` for
    unsupported value types.
    """
    _validate_options(delimiter, null)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"row {row}: record must be a sequence of values")
    if not values:
        raise ValueError(f"row {row}: record must have at least one column")
    fields = [
        _format_value(value, delimiter, null, row, column) for column, value in enumerate(values)
    ]
    return (delimiter.join(fields) + "\n").encode("utf-8")


def iter_copy_batches(
    rows: Iterable[Sequence[CopyValue]],
    max_batch_bytes: int,
    *,
    delimiter: str = "\t",
    null: str = "\\N",
) -> Iterator[CopyBatch]:
    """Yield batches of encoded records, each at most ``max_batch_bytes`` long.

    Records keep their input order and are never split across batches.  Every
    record must have the same number of columns as the first one.  Invalid
    options raise immediately; invalid records raise when they are reached.
    """
    if isinstance(max_batch_bytes, bool) or not isinstance(max_batch_bytes, int):
        raise TypeError("max_batch_bytes must be an int")
    if max_batch_bytes <= 0:
        raise ValueError("max_batch_bytes must be positive")
    _validate_options(delimiter, null)
    return _generate_batches(rows, max_batch_bytes, delimiter, null)


def _generate_batches(
    rows: Iterable[Sequence[CopyValue]],
    max_batch_bytes: int,
    delimiter: str,
    null: str,
) -> Iterator[CopyBatch]:
    width: int | None = None
    lines: list[bytes] = []
    size = 0
    first_row = 0
    index = 0
    for row_number, values in enumerate(rows):
        line = encode_copy_row(values, delimiter=delimiter, null=null, row=row_number)
        if width is None:
            width = len(values)
        elif len(values) != width:
            raise ValueError(f"row {row_number}: expected {width} columns, got {len(values)}")
        if len(line) > max_batch_bytes:
            raise ValueError(
                f"row {row_number}: encoded size {len(line)} exceeds max_batch_bytes "
                f"{max_batch_bytes}"
            )
        if lines and size + len(line) > max_batch_bytes:
            yield CopyBatch(index, first_row, len(lines), b"".join(lines))
            index += 1
            first_row = row_number
            lines = []
            size = 0
        lines.append(line)
        size += len(line)
    if lines:
        yield CopyBatch(index, first_row, len(lines), b"".join(lines))
